"""Analyze frozen risk selection on independently trained seeds 5, 6 and 7."""
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUNS = Path(__file__).resolve().parent
OUT = RUNS / "risk_checkpoint_new_seed_confirmation"
ANALYSIS = OUT / "analysis"
protocol = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
selection = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
SEEDS = protocol["new_training_seeds"]
assert SEEDS == [5, 6, 7]
N_BOOTSTRAP = 10000
T975_DF2 = 4.302652729911275


def metrics(rows):
    returns = np.asarray([r["return"] for r in rows], dtype=float)
    early = np.asarray([r["raw_steps"] < 1000 for r in rows], dtype=float)
    return {
        "return_mean": float(returns.mean()),
        "return_median": float(np.median(returns)),
        "return_std": float(returns.std(ddof=1)),
        "early_termination_rate": float(early.mean()),
        "worst_20pct_return_mean": float(np.sort(returns)[:40].mean()),
    }


def bootstrap(values, seed):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(N_BOOTSTRAP, len(values)))
    means = values[indices].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def cross_seed(values):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    std = float(values.std(ddof=1))
    half = T975_DF2 * std / math.sqrt(len(values))
    return {"per_seed": values.tolist(), "mean": mean, "descriptive_student_t_95pct_ci_df2": [mean-half, mean+half], "positive_seeds": int((values > 0).sum()), "negative_seeds": int((values < 0).sum())}


per_seed = {}
for index, seed in enumerate(SEEDS):
    selected_name = selection[str(seed)]["selected_model"]
    test_metrics, test_rows, hashes = {}, {}, {}
    for model in ("source_0", "selected"):
        data = json.loads((OUT / f"seed{seed}/test/{model}_policy.json").read_text(encoding="utf-8"))
        assert data["training_seed"] == seed
        rows = data["method_results"]["stochastic_k1"]["episodes_data"]
        assert len(rows) == 200
        assert [(r["env_seed"], r["policy_seed"]) for r in rows] == [(133000+i, 134000+i) for i in range(200)]
        expected_model = "source_0" if model == "source_0" else selected_name
        assert data["checkpoint_sha256"] == selection[str(seed)]["candidates"][expected_model]["checkpoint_sha256"]
        test_metrics[model] = metrics(rows)
        test_rows[model] = rows
        hashes[model] = data["checkpoint_sha256"]
    source, selected = test_rows["source_0"], test_rows["selected"]
    return_delta = np.asarray([b["return"] - a["return"] for a, b in zip(source, selected)], dtype=float)
    early_delta = np.asarray([(b["raw_steps"] < 1000) - (a["raw_steps"] < 1000) for a, b in zip(source, selected)], dtype=float)
    mean_change = float(return_delta.mean())
    early_change = float(early_delta.mean())
    tail_change = test_metrics["selected"]["worst_20pct_return_mean"] - test_metrics["source_0"]["worst_20pct_return_mean"]
    useful = mean_change > 0 and early_change <= 0.05 + 1e-12 and tail_change >= -100 - 1e-12
    preserved = mean_change >= 0 and early_change <= 0.05 + 1e-12 and tail_change >= -100 - 1e-12
    per_seed[str(seed)] = {
        "selected_model": selected_name,
        "checkpoint_sha256": hashes,
        "test_metrics": test_metrics,
        "selected_minus_source": {
            "return_mean_change": mean_change,
            "return_change_episode_bootstrap_95pct_ci": bootstrap(return_delta, 141000 + index*100),
            "return_median_change": test_metrics["selected"]["return_median"] - test_metrics["source_0"]["return_median"],
            "early_termination_rate_change": early_change,
            "early_change_episode_bootstrap_95pct_ci": bootstrap(early_delta, 141001 + index*100),
            "worst_20pct_return_mean_change": tail_change,
            "improved_episodes": int((return_delta > 1e-4).sum()),
            "worsened_episodes": int((return_delta < -1e-4).sum()),
        },
        "useful_effect_rule_passed": bool(useful),
        "preservation_rule_passed": bool(preserved),
    }

return_summary = cross_seed([per_seed[str(s)]["selected_minus_source"]["return_mean_change"] for s in SEEDS])
early_summary = cross_seed([per_seed[str(s)]["selected_minus_source"]["early_termination_rate_change"] for s in SEEDS])
tail_summary = cross_seed([per_seed[str(s)]["selected_minus_source"]["worst_20pct_return_mean_change"] for s in SEEDS])
all_useful = all(r["useful_effect_rule_passed"] for r in per_seed.values())
all_preserved = all(r["preservation_rule_passed"] for r in per_seed.values())
ANALYSIS.mkdir(parents=True, exist_ok=False)
result = {
    "evidence_status": protocol["evidence_status"],
    "new_training_seeds": SEEDS,
    "selection": selection,
    "per_seed": per_seed,
    "selected_minus_source_return_cross_seed": return_summary,
    "selected_minus_source_early_termination_cross_seed": early_summary,
    "selected_minus_source_worst_20pct_cross_seed": tail_summary,
    "all_three_useful_effect_rule_passed": bool(all_useful),
    "all_three_preservation_rule_passed": bool(all_preserved),
    "new_validation_episodes": 1800,
    "new_test_episodes_including_source_pairs": 1200,
    "guardrails": protocol["guardrails"],
}
(ANALYSIS / "new_seed_risk_confirmation_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
with (ANALYSIS / "new_seed_risk_confirmation_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["training_seed", "selected_model", "source_return", "selected_return", "return_change", "early_change", "worst20_change", "useful", "preserved"])
    for seed in SEEDS:
        row = per_seed[str(seed)]
        writer.writerow([seed, row["selected_model"], row["test_metrics"]["source_0"]["return_mean"], row["test_metrics"]["selected"]["return_mean"], row["selected_minus_source"]["return_mean_change"], row["selected_minus_source"]["early_termination_rate_change"], row["selected_minus_source"]["worst_20pct_return_mean_change"], row["useful_effect_rule_passed"], row["preservation_rule_passed"]])

plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
x = np.arange(3)
values = return_summary["per_seed"]
intervals = [per_seed[str(s)]["selected_minus_source"]["return_change_episode_bootstrap_95pct_ci"] for s in SEEDS]
lows, highs = np.array([v[0] for v in intervals]), np.array([v[1] for v in intervals])
labels = [f"Seed {s}\n{per_seed[str(s)]['selected_model']}" for s in SEEDS]
bars = axes[0].bar(x, values, yerr=np.vstack([np.array(values)-lows, highs-np.array(values)]), capsize=6, color=["#E3AC62", "#7E9FDF", "#62BBA4"], alpha=0.82)
axes[0].axhline(0, color="#333333", linestyle="--", linewidth=1)
axes[0].set_xticks(x, labels)
axes[0].set_ylabel("Selected minus source return")
axes[0].set_title("A. Independent-seed paired return change", fontweight="bold")
axes[0].spines[["top", "right"]].set_visible(False)
for bar, value in zip(bars, values):
    axes[0].annotate(f"{value:+.1f}", (bar.get_x()+bar.get_width()/2, value), xytext=(0, 5 if value >= 0 else -15), textcoords="offset points", ha="center", fontweight="bold")
width = 0.34
source_tail = [per_seed[str(s)]["test_metrics"]["source_0"]["worst_20pct_return_mean"] for s in SEEDS]
selected_tail = [per_seed[str(s)]["test_metrics"]["selected"]["worst_20pct_return_mean"] for s in SEEDS]
axes[1].bar(x-width/2, source_tail, width, label="Source", color="#4B5563", alpha=0.82)
axes[1].bar(x+width/2, selected_tail, width, label="Selected", color="#187B67", alpha=0.82)
axes[1].set_xticks(x, [f"Seed {s}" for s in SEEDS])
axes[1].set_ylabel("Worst 20% mean return")
axes[1].set_title("B. Tail performance on new training seeds", fontweight="bold")
axes[1].legend()
axes[1].spines[["top", "right"]].set_visible(False)
fig.suptitle("Frozen risk-aware selection: independent new-seed confirmation", fontsize=17, fontweight="bold")
fig.text(0.5, 0.01, "New training seeds 5, 6 and 7; new validation and test seed pairs. Error bars describe evaluation variability only.", ha="center", fontsize=10, color="#4B5563")
fig.tight_layout(rect=[0, 0.06, 1, 0.92])
fig.savefig(ANALYSIS / "new_seed_risk_confirmation.png", dpi=180, bbox_inches="tight")
plt.close(fig)

lines = [
    "# Independent new-seed risk-selection confirmation",
    "",
    "The selector was frozen before training seeds 5, 6 and 7. No previous validation or test episodes are pooled into this analysis.",
    "",
    "| Seed | Selected | Source return | Selected return | Return change | Early-rate change | Worst-20% change | Useful | Preserved |",
    "|---|---|---:|---:|---:|---:|---:|---|---|",
]
for seed in SEEDS:
    row = per_seed[str(seed)]
    d = row["selected_minus_source"]
    lines.append(f"| {seed} | {row['selected_model']} | {row['test_metrics']['source_0']['return_mean']:.2f} | {row['test_metrics']['selected']['return_mean']:.2f} | {d['return_mean_change']:+.2f} | {100*d['early_termination_rate_change']:+.1f} pp | {d['worst_20pct_return_mean_change']:+.2f} | {row['useful_effect_rule_passed']} | {row['preservation_rule_passed']} |")
lines.extend(["", f"All three useful-effect rules passed: **{all_useful}**.", "", f"All three preservation rules passed: **{all_preserved}**.", "", f"Three-seed mean return change: **{return_summary['mean']:+.2f}**; positive seeds: **{return_summary['positive_seeds']} / 3**.", "", "A source fallback is preservation, not positive improvement. Results remain limited to the shortened Walker2D protocol.", ""])
(ANALYSIS / "New_Seed_Risk_Confirmation_Findings.md").write_text("\n".join(lines), encoding="utf-8")
print(json.dumps({"selected": {str(s): per_seed[str(s)]["selected_model"] for s in SEEDS}, "return_changes": values, "mean_return_change": return_summary["mean"], "all_three_useful_effect_rule_passed": all_useful, "all_three_preservation_rule_passed": all_preserved}, indent=2))
