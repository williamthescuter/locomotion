"""Analyze held-out test results for the preregistered risk-aware checkpoint selector."""
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUNS = Path(__file__).resolve().parent
OUT = RUNS / "risk_checkpoint_selection_exploratory"
ANALYSIS = OUT / "analysis"
SEEDS = [2, 3, 4]
N_BOOTSTRAP = 10000
T975_DF2 = 4.302652729911275
protocol = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
selection = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
assert protocol["held_out_test"]["total_test_episodes_including_source_pairs"] == 1200


def metrics(rows):
    returns = np.asarray([row["return"] for row in rows], dtype=np.float64)
    early = np.asarray([row["raw_steps"] < 1000 for row in rows], dtype=np.float64)
    return {
        "return_mean": float(returns.mean()),
        "return_median": float(np.median(returns)),
        "return_std": float(returns.std(ddof=1)),
        "early_termination_rate": float(early.mean()),
        "worst_20pct_return_mean": float(np.sort(returns)[:40].mean()),
    }


def bootstrap(values, seed):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(N_BOOTSTRAP, len(values)))
    means = values[indices].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def cross_seed(values):
    values = np.asarray(values, dtype=np.float64)
    mean = float(values.mean())
    std = float(values.std(ddof=1))
    half_width = T975_DF2 * std / math.sqrt(len(values))
    return {
        "per_seed": [float(x) for x in values],
        "mean": mean,
        "descriptive_student_t_95pct_ci_df2": [mean - half_width, mean + half_width],
        "positive_seeds": int((values > 0).sum()),
    }


per_seed = {}
for index, seed in enumerate(SEEDS):
    selected = selection[str(seed)]["selected_model"]
    rows_by_model = {}
    model_metrics = {}
    hashes = {}
    for model in ("source_0", "selected"):
        data = json.loads((OUT / f"seed{seed}/test/{model}_policy.json").read_text(encoding="utf-8"))
        assert data["training_seed"] == seed
        rows = data["method_results"]["stochastic_k1"]["episodes_data"]
        assert len(rows) == 200
        assert [(r["env_seed"], r["policy_seed"]) for r in rows] == [
            (113000 + i, 114000 + i) for i in range(200)
        ]
        if model == "selected":
            assert data["checkpoint_sha256"] == selection[str(seed)]["selected_checkpoint_sha256"]
        rows_by_model[model] = rows
        model_metrics[model] = metrics(rows)
        hashes[model] = data["checkpoint_sha256"]
    source = rows_by_model["source_0"]
    chosen = rows_by_model["selected"]
    return_delta = np.asarray([b["return"] - a["return"] for a, b in zip(source, chosen)], dtype=np.float64)
    early_delta = np.asarray([(b["raw_steps"] < 1000) - (a["raw_steps"] < 1000) for a, b in zip(source, chosen)], dtype=np.float64)
    mean_change = float(return_delta.mean())
    early_change = float(early_delta.mean())
    tail_change = model_metrics["selected"]["worst_20pct_return_mean"] - model_metrics["source_0"]["worst_20pct_return_mean"]
    useful = mean_change > 0 and early_change <= 0.05 + 1e-12 and tail_change >= -100 - 1e-12
    per_seed[str(seed)] = {
        "selected_model": selected,
        "checkpoint_sha256": hashes,
        "test_metrics": model_metrics,
        "selected_minus_source": {
            "return_mean_change": mean_change,
            "return_change_episode_bootstrap_95pct_ci": bootstrap(return_delta, 121000 + index * 100),
            "return_median_change": model_metrics["selected"]["return_median"] - model_metrics["source_0"]["return_median"],
            "early_termination_rate_change": early_change,
            "early_change_episode_bootstrap_95pct_ci": bootstrap(early_delta, 121001 + index * 100),
            "worst_20pct_return_mean_change": tail_change,
            "improved_episodes": int((return_delta > 1e-4).sum()),
            "worsened_episodes": int((return_delta < -1e-4).sum()),
        },
        "useful_effect_rule_passed": bool(useful),
    }

return_summary = cross_seed([per_seed[str(s)]["selected_minus_source"]["return_mean_change"] for s in SEEDS])
early_summary = cross_seed([per_seed[str(s)]["selected_minus_source"]["early_termination_rate_change"] for s in SEEDS])
tail_summary = cross_seed([per_seed[str(s)]["selected_minus_source"]["worst_20pct_return_mean_change"] for s in SEEDS])
all_pass = all(row["useful_effect_rule_passed"] for row in per_seed.values())
ANALYSIS.mkdir(parents=True, exist_ok=False)
result = {
    "evidence_status": protocol["evidence_status"],
    "selection": selection,
    "per_seed": per_seed,
    "selected_minus_source_return_cross_seed": return_summary,
    "selected_minus_source_early_termination_cross_seed": early_summary,
    "selected_minus_source_worst_20pct_cross_seed": tail_summary,
    "all_three_useful_effect_rule_passed": bool(all_pass),
    "new_test_episodes_including_source_pairs": 1200,
    "guardrails": protocol["guardrails"],
}
(ANALYSIS / "risk_checkpoint_selection_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
with (ANALYSIS / "risk_checkpoint_selection_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["training_seed", "selected_model", "source_return", "selected_return", "return_change", "early_change", "worst20_change", "useful_rule_passed"])
    for seed in SEEDS:
        row = per_seed[str(seed)]
        writer.writerow([seed, row["selected_model"], row["test_metrics"]["source_0"]["return_mean"], row["test_metrics"]["selected"]["return_mean"], row["selected_minus_source"]["return_mean_change"], row["selected_minus_source"]["early_termination_rate_change"], row["selected_minus_source"]["worst_20pct_return_mean_change"], row["useful_effect_rule_passed"]])

plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
x = np.arange(3)
labels = [f"Seed {s}\n{per_seed[str(s)]['selected_model']}" for s in SEEDS]
values = return_summary["per_seed"]
intervals = [per_seed[str(s)]["selected_minus_source"]["return_change_episode_bootstrap_95pct_ci"] for s in SEEDS]
lows = np.array([v[0] for v in intervals])
highs = np.array([v[1] for v in intervals])
bars = axes[0].bar(x, values, yerr=np.vstack([np.array(values)-lows, highs-np.array(values)]), capsize=6, color=["#E3AC62", "#7E9FDF", "#62BBA4"], alpha=0.82)
axes[0].axhline(0, color="#333333", linestyle="--", linewidth=1)
axes[0].set_xticks(x, labels)
axes[0].set_ylabel("Selected minus source return")
axes[0].set_title("A. Held-out paired return change", fontweight="bold")
axes[0].spines[["top", "right"]].set_visible(False)
for bar, value in zip(bars, values):
    axes[0].annotate(f"{value:+.1f}", (bar.get_x()+bar.get_width()/2, value), xytext=(0, 5 if value >= 0 else -15), textcoords="offset points", ha="center", fontweight="bold")
source_tail = [per_seed[str(s)]["test_metrics"]["source_0"]["worst_20pct_return_mean"] for s in SEEDS]
selected_tail = [per_seed[str(s)]["test_metrics"]["selected"]["worst_20pct_return_mean"] for s in SEEDS]
width = 0.34
axes[1].bar(x-width/2, source_tail, width, label="Source", color="#4B5563", alpha=0.82)
axes[1].bar(x+width/2, selected_tail, width, label="Selected", color="#187B67", alpha=0.82)
axes[1].set_xticks(x, [f"Seed {s}" for s in SEEDS])
axes[1].set_ylabel("Worst 20% mean return")
axes[1].set_title("B. Tail performance on held-out test", fontweight="bold")
axes[1].legend()
axes[1].spines[["top", "right"]].set_visible(False)
fig.suptitle("Risk-aware checkpoint selection: held-out evaluation", fontsize=17, fontweight="bold")
fig.text(0.5, 0.01, "Exploratory evaluation on existing training seeds. Error bars describe evaluation variability only.", ha="center", fontsize=10, color="#4B5563")
fig.tight_layout(rect=[0, 0.06, 1, 0.92])
fig.savefig(ANALYSIS / "risk_checkpoint_selection.png", dpi=180, bbox_inches="tight")
plt.close(fig)

lines = [
    "# Risk-aware checkpoint selection findings",
    "",
    "This is an exploratory held-out evaluation on existing training seeds, not independent new-training-seed confirmation.",
    "",
    "| Training seed | Selected model | Source return | Selected return | Return change | Early-rate change | Worst-20% change | Useful rule |",
    "|---|---|---:|---:|---:|---:|---:|---|",
]
for seed in SEEDS:
    row = per_seed[str(seed)]
    delta = row["selected_minus_source"]
    lines.append(f"| {seed} | {row['selected_model']} | {row['test_metrics']['source_0']['return_mean']:.2f} | {row['test_metrics']['selected']['return_mean']:.2f} | {delta['return_mean_change']:+.2f} | {100*delta['early_termination_rate_change']:+.1f} pp | {delta['worst_20pct_return_mean_change']:+.2f} | {row['useful_effect_rule_passed']} |")
lines.extend([
    "",
    f"All three useful-effect rules passed: **{all_pass}**.",
    "",
    f"Three-seed mean return change: **{return_summary['mean']:+.2f}**; positive seeds: **{return_summary['positive_seeds']} / 3**.",
    "",
    "No test-based checkpoint, threshold, seed, or endpoint replacement is permitted. A passing exploratory result still requires confirmation on newly trained independent seeds.",
    "",
])
(ANALYSIS / "Risk_Checkpoint_Selection_Findings.md").write_text("\n".join(lines), encoding="utf-8")
print(json.dumps({"selected": {str(s): per_seed[str(s)]["selected_model"] for s in SEEDS}, "return_changes": values, "mean_return_change": return_summary["mean"], "all_three_useful_effect_rule_passed": all_pass}, indent=2))
