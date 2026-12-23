"""Analyze preregistered online-continuation confirmation across three training seeds."""
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUNS = Path(__file__).resolve().parent
ROOT = RUNS / "online_continuation_confirmation"
OUT = ROOT / "analysis"
SEEDS = [2, 3, 4]
MODELS = ["source_0", "online_80k"]
N_BOOTSTRAP = 10000
T975_DF2 = 4.302652729911275

protocol = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
rule = protocol["confirmation_rule"]
assert rule["confirmation_training_seeds"] == [3, 4]
assert rule["confirmation_evaluation_all_training_seeds"] == SEEDS
assert rule["confirmation_full_episodes"] == 600
assert rule["confirmation_environment_seeds"] == "93000..93099"
assert rule["confirmation_policy_seeds"] == "94000..94099"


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
        "per_seed": [float(value) for value in values],
        "mean": mean,
        "min": float(values.min()),
        "max": float(values.max()),
        "sample_std": std,
        "descriptive_student_t_95pct_ci_df2": [mean - half_width, mean + half_width],
        "positive_seeds": int((values > 0).sum()),
        "negative_seeds": int((values < 0).sum()),
    }


per_seed = {}
for seed_index, seed in enumerate(SEEDS):
    validation = json.loads((ROOT / f"seed{seed}/validation.json").read_text(encoding="utf-8"))
    assert validation["passed"] is True
    assert validation["new_environment_transitions"] == 80000
    rows_by_model = {}
    metrics = {}
    for model in MODELS:
        data = json.loads((ROOT / f"seed{seed}/evaluation/{model}_policy.json").read_text(encoding="utf-8"))
        rows = data["method_results"]["stochastic_k1"]["episodes_data"]
        assert len(rows) == 100
        assert [(row["env_seed"], row["policy_seed"]) for row in rows] == [
            (93000 + index, 94000 + index) for index in range(100)
        ]
        rows_by_model[model] = rows
        returns = np.asarray([row["return"] for row in rows], dtype=np.float64)
        early = np.asarray([row["raw_steps"] < 1000 for row in rows], dtype=np.float64)
        metrics[model] = {
            "return_mean": float(returns.mean()),
            "return_median": float(np.median(returns)),
            "return_std": float(returns.std(ddof=1)),
            "early_termination_rate": float(early.mean()),
            "early_termination_episodes": int(early.sum()),
            "worst_20pct_return_mean": float(np.sort(returns)[:20].mean()),
        }
    source_rows = rows_by_model["source_0"]
    online_rows = rows_by_model["online_80k"]
    return_delta = np.asarray([b["return"] - a["return"] for a, b in zip(source_rows, online_rows)], dtype=np.float64)
    early_delta = np.asarray(
        [(b["raw_steps"] < 1000) - (a["raw_steps"] < 1000) for a, b in zip(source_rows, online_rows)],
        dtype=np.float64,
    )
    per_seed[str(seed)] = {
        "new_environment_transitions": validation["new_environment_transitions"],
        "actor_updates_added": validation["actor_updates_added"],
        "noise_critic_updates_added": validation["noise_critic_updates_added"],
        "policy_metrics": metrics,
        "online_minus_source": {
            "return_mean_change": float(return_delta.mean()),
            "return_change_evaluation_bootstrap_95pct_ci": bootstrap(return_delta, 111000 + seed_index * 100),
            "early_termination_rate_change": float(early_delta.mean()),
            "early_termination_change_evaluation_bootstrap_95pct_ci": bootstrap(early_delta, 111001 + seed_index * 100),
            "return_improved_episodes": int((return_delta > 1e-4).sum()),
            "return_worsened_episodes": int((return_delta < -1e-4).sum()),
        },
    }

return_summary = cross_seed([per_seed[str(seed)]["online_minus_source"]["return_mean_change"] for seed in SEEDS])
early_summary = cross_seed([per_seed[str(seed)]["online_minus_source"]["early_termination_rate_change"] for seed in SEEDS])
OUT.mkdir(parents=True, exist_ok=False)
result = {
    "scope": "Preregistered online continuation confirmation on new evaluation seed pairs",
    "experimental_unit": "Independent training seed",
    "training_seeds": SEEDS,
    "new_confirmation_episodes": 600,
    "per_seed": per_seed,
    "online_minus_source_return_cross_seed": return_summary,
    "online_minus_source_early_termination_cross_seed": early_summary,
    "guardrails": protocol["guardrails"] + [
        "Three-seed Student-t intervals are descriptive with df=2",
        "Episode bootstrap intervals describe evaluation variability, not training-seed uncertainty",
        "Development and confirmation evaluation sets are reported separately and not pooled",
    ],
}
(OUT / "online_continuation_confirmation_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

with (OUT / "online_continuation_confirmation_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["training_seed", "model", "return_mean", "return_median", "early_termination_rate", "worst_20pct_return_mean"])
    for seed in SEEDS:
        for model in MODELS:
            row = per_seed[str(seed)]["policy_metrics"][model]
            writer.writerow([seed, model, row["return_mean"], row["return_median"], row["early_termination_rate"], row["worst_20pct_return_mean"]])
with (OUT / "online_continuation_confirmation_contrasts.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["training_seed", "return_change", "return_ci_low", "return_ci_high", "early_change", "early_ci_low", "early_ci_high"])
    for seed in SEEDS:
        row = per_seed[str(seed)]["online_minus_source"]
        writer.writerow([seed, row["return_mean_change"], *row["return_change_evaluation_bootstrap_95pct_ci"], row["early_termination_rate_change"], *row["early_termination_change_evaluation_bootstrap_95pct_ci"]])

plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
x = np.arange(3)
width = 0.34
for offset, model, color, label in ((-width / 2, "source_0", "#4B5563", "Source"), (width / 2, "online_80k", "#187B67", "Online 80k")):
    values = [per_seed[str(seed)]["policy_metrics"][model]["return_mean"] for seed in SEEDS]
    axes[0].bar(x + offset, values, width, color=color, alpha=0.82, label=label)
axes[0].set_xticks(x, ["Seed 2", "Seed 3", "Seed 4"])
axes[0].set_ylabel("Mean K=1 return")
axes[0].set_title("A. Source versus online continuation", fontweight="bold")
axes[0].legend()
axes[0].spines[["top", "right"]].set_visible(False)
primary = np.asarray(return_summary["per_seed"])
intervals = [per_seed[str(seed)]["online_minus_source"]["return_change_evaluation_bootstrap_95pct_ci"] for seed in SEEDS]
lows = np.asarray([interval[0] for interval in intervals])
highs = np.asarray([interval[1] for interval in intervals])
bars = axes[1].bar(x, primary, yerr=np.vstack([primary - lows, highs - primary]), capsize=6, color=["#E3AC62", "#7E9FDF", "#62BBA4"], alpha=0.8, width=0.62)
axes[1].axhline(0, color="#333333", linestyle="--", linewidth=1)
axes[1].set_xticks(x, ["Seed 2", "Seed 3", "Seed 4"])
axes[1].set_ylabel("Online 80k minus source")
axes[1].set_title("B. Paired return improvement", fontweight="bold")
axes[1].spines[["top", "right"]].set_visible(False)
for bar, value in zip(bars, primary):
    axes[1].annotate(f"{value:+.1f}", (bar.get_x() + bar.get_width() / 2, value), xytext=(0, 5 if value >= 0 else -15), textcoords="offset points", ha="center", fontweight="bold")
fig.suptitle("Online continuation: independent confirmation evaluation", fontsize=17, fontweight="bold")
fig.text(0.5, 0.01, "New environment seeds 93000..93099 and policy seeds 94000..94099. Error bars describe evaluation variability only.", ha="center", fontsize=10, color="#4B5563")
fig.tight_layout(rect=[0, 0.05, 1, 0.92])
fig.savefig(OUT / "online_continuation_confirmation.png", dpi=180, bbox_inches="tight")
plt.close(fig)

lines = [
    "# Online continuation confirmation findings",
    "",
    "The confirmation uses new evaluation seed pairs and all three independent training seeds. Development-seed pilot outcomes are not pooled into this analysis.",
    "",
    "| Training seed | Source return | Online-80K return | Online−source | Source early rate | Online early rate |",
    "|---|---:|---:|---:|---:|---:|",
]
for seed in SEEDS:
    row = per_seed[str(seed)]
    lines.append(f"| {seed} | {row['policy_metrics']['source_0']['return_mean']:.2f} | {row['policy_metrics']['online_80k']['return_mean']:.2f} | {row['online_minus_source']['return_mean_change']:+.2f} | {100 * row['policy_metrics']['source_0']['early_termination_rate']:.1f}% | {100 * row['policy_metrics']['online_80k']['early_termination_rate']:.1f}% |")
lines.extend([
    "",
    f"Three-seed mean online−source return change: **{return_summary['mean']:+.2f}**, descriptive 95% interval [{return_summary['descriptive_student_t_95pct_ci_df2'][0]:+.2f}, {return_summary['descriptive_student_t_95pct_ci_df2'][1]:+.2f}].",
    "",
    f"Positive per-seed return changes: **{return_summary['positive_seeds']} / 3**. Mean early-termination-rate change: **{early_summary['mean']:+.2f}**.",
    "",
    "These results remain limited to shortened Walker2D online continuation. Three training seeds and MuJoCo early termination do not establish real-robot generalization or a unique causal mechanism.",
    "",
])
(OUT / "Online_Continuation_Confirmation_Findings.md").write_text("\n".join(lines), encoding="utf-8")
print(json.dumps({"output": str(OUT), "primary_per_seed": return_summary["per_seed"], "primary_mean": return_summary["mean"], "positive_seeds": return_summary["positive_seeds"], "early_change_mean": early_summary["mean"]}, indent=2))
