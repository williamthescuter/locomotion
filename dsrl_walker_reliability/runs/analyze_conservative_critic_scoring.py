"""Development-selected, fresh-state test of twin-critic disagreement penalties.

Only stored candidate scores and paired realized returns are used. No simulator
rollouts, training, or checkpoint modifications are performed by this analysis.
"""
import argparse
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--dose", choices=["100k", "400k"], default="100k")
parser.add_argument("--fixed-rule", default=None, help="Evaluate a pre-selected rule without retuning on this dose's development states")
args = parser.parse_args()

RUNS = Path(__file__).resolve().parent
DEV_PATH = RUNS / "critic_audit_seed1.json" if args.dose == "100k" else RUNS / "400k_seed1" / "critic_audit.json"
FRESH_PATH = RUNS / "fresh_critic_confirmation" / f"{args.dose}_seed1.json"
dev = json.loads(DEV_PATH.read_text(encoding="utf-8"))
fresh = json.loads(FRESH_PATH.read_text(encoding="utf-8"))
assert dev["checkpoint_sha256"] == fresh["checkpoint_sha256"]
assert len(dev["states_data"]) == 16
assert len(fresh["states_data"]) == fresh["states_completed"] == 32
assert fresh["candidate_k"] == 4 and fresh["followups_per_candidate"] == 4
assert "summary" in fresh

RULE_NAMES = [
    "min_q_baseline",
    "mean_q",
    "min_q_minus_0.25_disagreement",
    "min_q_minus_0.5_disagreement",
    "min_q_minus_1_disagreement",
    "min_q_minus_2_disagreement",
]


def scores(rule, row):
    q1 = np.asarray(row["q1"], dtype=np.float64)
    q2 = np.asarray(row["q2"], dtype=np.float64)
    minimum = np.minimum(q1, q2)
    disagreement = np.abs(q1 - q2)
    if rule == "min_q_baseline":
        return minimum
    if rule == "mean_q":
        return (q1 + q2) / 2
    penalty = float(rule.split("minus_")[1].split("_disagreement")[0])
    return minimum - penalty * disagreement


def rankdata(values):
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    result = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        result[order[start:end]] = (start + end - 1) / 2 + 1
        start = end
    return result


def evaluate(data, rule):
    records = []
    for row in data["states_data"]:
        predicted = scores(rule, row)
        actual = np.asarray(row["actual_mean_returns"], dtype=np.float64)
        selected = int(predicted.argmax())
        oracle = int(actual.argmax())
        predicted_ranks = rankdata(predicted)
        actual_ranks = rankdata(actual)
        spearman = float(np.corrcoef(predicted_ranks, actual_ranks)[0, 1])
        concordant = 0
        total = 0
        for i in range(len(predicted)):
            for j in range(i + 1, len(predicted)):
                p = predicted[i] - predicted[j]
                a = actual[i] - actual[j]
                if p != 0 and a != 0:
                    concordant += int(np.sign(p) == np.sign(a))
                    total += 1
        records.append({
            "state_index": row["state_index"],
            "selected_index": selected,
            "spearman": spearman,
            "pairwise_concordant": concordant,
            "pairwise_total": total,
            "top1_accuracy": float(selected == oracle),
            "regret_magnitude": float(actual[oracle] - actual[selected]),
            "selection_lift": float(actual[selected] - actual.mean()),
        })
    return records


def summarize(records):
    return {
        "states": len(records),
        "mean_spearman": float(np.mean([r["spearman"] for r in records])),
        "pairwise_concordance_rate": float(sum(r["pairwise_concordant"] for r in records) / sum(r["pairwise_total"] for r in records)),
        "top1_oracle_accuracy": float(np.mean([r["top1_accuracy"] for r in records])),
        "mean_regret_magnitude": float(np.mean([r["regret_magnitude"] for r in records])),
        "mean_selection_lift": float(np.mean([r["selection_lift"] for r in records])),
    }


def bootstrap_difference(selected_records, baseline_records, key, pairwise=False):
    rng = np.random.default_rng(20261218)
    deltas = np.empty(10000, dtype=np.float64)
    for index in range(10000):
        indices = rng.integers(0, len(selected_records), len(selected_records))
        if pairwise:
            chosen = [sum(selected_records[i]["pairwise_concordant"] for i in indices) / sum(selected_records[i]["pairwise_total"] for i in indices),
                      sum(baseline_records[i]["pairwise_concordant"] for i in indices) / sum(baseline_records[i]["pairwise_total"] for i in indices)]
        else:
            chosen = [np.mean([records[i][key] for i in indices]) for records in [selected_records, baseline_records]]
        deltas[index] = chosen[0] - chosen[1]
    return [float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))]


dev_records = {rule: evaluate(dev, rule) for rule in RULE_NAMES}
fresh_records = {rule: evaluate(fresh, rule) for rule in RULE_NAMES}
dev_metrics = {rule: summarize(records) for rule, records in dev_records.items()}
fresh_metrics = {rule: summarize(records) for rule, records in fresh_records.items()}
# Default selection uses development states only. A fixed rule carries the
# original 100k development choice to 400k without any retuning.
if args.fixed_rule is not None:
    assert args.fixed_rule in RULE_NAMES, args.fixed_rule
    selected_rule = args.fixed_rule
else:
    selected_rule = max(RULE_NAMES, key=lambda rule: (dev_metrics[rule]["mean_selection_lift"], -RULE_NAMES.index(rule)))
comparison = {}
for key in ["mean_spearman", "top1_oracle_accuracy", "mean_regret_magnitude", "mean_selection_lift"]:
    record_key = {"mean_spearman": "spearman", "top1_oracle_accuracy": "top1_accuracy", "mean_regret_magnitude": "regret_magnitude", "mean_selection_lift": "selection_lift"}[key]
    delta = np.asarray([r[record_key] for r in fresh_records[selected_rule]]) - np.asarray([r[record_key] for r in fresh_records["min_q_baseline"]])
    comparison[key] = {
        "change_selected_rule_minus_min_q": float(delta.mean()),
        "paired_state_bootstrap_95pct_ci": bootstrap_difference(fresh_records[selected_rule], fresh_records["min_q_baseline"], record_key),
    }
comparison["pairwise_concordance_rate"] = {
    "change_selected_rule_minus_min_q": fresh_metrics[selected_rule]["pairwise_concordance_rate"] - fresh_metrics["min_q_baseline"]["pairwise_concordance_rate"],
    "paired_state_bootstrap_95pct_ci": bootstrap_difference(fresh_records[selected_rule], fresh_records["min_q_baseline"], "", pairwise=True),
}

report = {
    "scope": f"Exploratory conservative action-critic scoring for the {args.dose} seed1 model",
    "protocol": (
        f"Freeze {args.fixed_rule} from the original 100k development study; apply it without retuning to the 400k model's 32 disjoint fresh states."
        if args.fixed_rule else
        "Select one scoring rule by mean selection lift on 16 development states; evaluate that frozen rule on 32 disjoint fresh states. Other fresh-rule results are shown for transparency, not as independent confirmations."
    ),
    "checkpoint_sha256": fresh["checkpoint_sha256"],
    "selected_rule": selected_rule,
    "selected_rule_on_development": selected_rule if args.fixed_rule is None else None,
    "development_metrics": dev_metrics,
    "fresh_metrics": fresh_metrics,
    "fresh_selected_rule_vs_baseline": comparison,
    "guardrails": [
        "Realized returns are four-follow-up Monte Carlo estimates, not exact expected Q values.",
        "State-level candidate selection does not establish episode-level walking improvement; any promising rule requires new-seed policy evaluation.",
        "The same fresh states are used to compare the selected rule and baseline, but not to select the rule.",
        "All rules use the official twin action critic; no critic retraining is performed.",
    ],
}
out = RUNS / "fresh_critic_confirmation" / f"conservative_scoring_{args.dose}_seed1.json"
out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"selected_rule": selected_rule, "development": dev_metrics[selected_rule], "fresh_baseline": fresh_metrics["min_q_baseline"], "fresh_selected": fresh_metrics[selected_rule], "fresh_comparison": comparison}, indent=2))
