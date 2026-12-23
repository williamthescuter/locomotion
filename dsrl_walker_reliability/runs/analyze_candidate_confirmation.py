import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUNS_DIR = Path(__file__).resolve().parent
SEEDS = [1, 2, 3]
METHODS = ["stochastic_k1", "stochastic_k4"]
LABELS = {"stochastic_k1": "Stochastic\nK=1", "stochastic_k4": "Critic selected\nK=4"}
COLORS = {"stochastic_k1": "#6B7280", "stochastic_k4": "#2563EB"}

models = {}
for seed in SEEDS:
    path = RUNS_DIR / f"candidate_confirm_stochastic_k4_seed{seed}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    development = json.loads((RUNS_DIR / f"candidate_eval_seed{seed}.json").read_text(encoding="utf-8"))
    assert data["training_seed"] == seed
    assert set(data["method_results"]) == set(METHODS)
    assert data["checkpoint_sha256"] == development["checkpoint_sha256"]
    for method in METHODS:
        rows = data["method_results"][method]["episodes_data"]
        assert len(rows) == 20
        seeds = [(row["env_seed"], row["policy_seed"]) for row in rows]
        assert seeds == [(11000 + i, 21000 + i) for i in range(20)]
    models[seed] = data


def episode_metrics(rows):
    returns = np.array([row["return"] for row in rows], dtype=np.float64)
    lengths = np.array([row["raw_steps"] for row in rows], dtype=np.int64)
    return {
        "return_mean": float(returns.mean()),
        "return_median": float(np.median(returns)),
        "return_min": float(returns.min()),
        "worst_20pct_return_mean_cvar": float(np.sort(returns)[:math.ceil(len(returns) * 0.2)].mean()),
        "early_termination_rate": float((lengths < 1000).mean()),
        "early_termination_episodes": int((lengths < 1000).sum()),
        "full_length_episodes": int((lengths == 1000).sum()),
        "raw_length_mean": float(lengths.mean()),
        "mean_action_selection_ms": float(np.mean([row["mean_action_selection_ms"] for row in rows])),
    }


per_method = {}
for method in METHODS:
    seed_records = []
    all_rows = []
    paired_returns = []
    paired_lengths = []
    baseline_early = []
    method_early = []
    for seed in SEEDS:
        rows = models[seed]["method_results"][method]["episodes_data"]
        baseline_rows = models[seed]["method_results"]["stochastic_k1"]["episodes_data"]
        seed_records.append({"training_seed": seed, **episode_metrics(rows)})
        all_rows.extend((seed, row) for row in rows)
        paired_returns.extend(row["return"] - base["return"] for row, base in zip(rows, baseline_rows))
        paired_lengths.extend(row["raw_steps"] - base["raw_steps"] for row, base in zip(rows, baseline_rows))
        baseline_early.extend(base["raw_steps"] < 1000 for base in baseline_rows)
        method_early.extend(row["raw_steps"] < 1000 for row in rows)

    rows_only = [row for _, row in all_rows]
    pooled = episode_metrics(rows_only)
    pooled["return_std_sample"] = float(np.std([row["return"] for row in rows_only], ddof=1))
    paired_returns = np.array(paired_returns, dtype=np.float64)
    paired_lengths = np.array(paired_lengths, dtype=np.float64)
    baseline_early = np.array(baseline_early, dtype=bool)
    method_early = np.array(method_early, dtype=bool)
    per_method[method] = {
        "per_training_seed": seed_records,
        "pooled_60_episode_descriptive": pooled,
        "paired_vs_stochastic_k1": {
            "mean_return_difference": float(paired_returns.mean()),
            "median_return_difference": float(np.median(paired_returns)),
            "improved_episodes": int((paired_returns > 1e-4).sum()),
            "worsened_episodes": int((paired_returns < -1e-4).sum()),
            "unchanged_episodes": int((np.abs(paired_returns) <= 1e-4).sum()),
            "early_termination_rate_difference": float((method_early.astype(int) - baseline_early.astype(int)).mean()),
            "early_terminations_prevented": int((baseline_early & ~method_early).sum()),
            "early_terminations_induced": int((~baseline_early & method_early).sum()),
            "mean_raw_length_difference": float(paired_lengths.mean()),
        },
    }

report = {
    "scope": "Fresh-seed confirmation of K=4 inference-time critic selection; no retraining",
    "validation": {
        "three_training_seeds": SEEDS,
        "methods": METHODS,
        "episodes_per_method_per_seed": 20,
        "total_episodes": 120,
        "fresh_seed_pairs": "env=11000..11019; policy=21000..21019",
        "same_fixed_seed_pairs_across_methods": True,
        "checkpoint_hashes_match_development_runs": True,
    },
    "per_method": per_method,
    "interpretation": "Fresh confirmation is decisive for whether the development-set K=4 improvement generalizes; pooled results remain descriptive.",
}
(RUNS_DIR / "candidate_confirmation_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

with (RUNS_DIR / "candidate_confirmation_paired_episodes.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["training_seed", "episode_index", "env_seed", "policy_seed", "method", "return", "raw_steps", "early_termination", "return_difference_vs_stochastic_k1", "mean_action_selection_ms"])
    for seed in SEEDS:
        baseline_rows = models[seed]["method_results"]["stochastic_k1"]["episodes_data"]
        for method in METHODS:
            rows = models[seed]["method_results"][method]["episodes_data"]
            for baseline, row in zip(baseline_rows, rows):
                writer.writerow([seed, row["episode_index"] + 1, row["env_seed"], row["policy_seed"], method, row["return"], row["raw_steps"], row["raw_steps"] < 1000, row["return"] - baseline["return"], row["mean_action_selection_ms"]])

plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle("K=4 critic selection — fresh-seed confirmation", fontsize=18, fontweight="bold", y=0.985)
x = np.arange(len(METHODS))
rng = np.random.default_rng(7)
panels = [
    ("return_mean", "A. Mean episode return", "Return (higher is better)", False),
    ("early_termination_rate", "B. Early-termination rate", "Rate (lower is better)", True),
    ("worst_20pct_return_mean_cvar", "C. Worst-20% mean return", "Return (higher is better)", False),
    ("mean_action_selection_ms", "D. Action-selection time", "Milliseconds per action block (lower is better)", False),
]
for ax, (key, title, ylabel, percentage) in zip(axes.flat, panels):
    values = [per_method[method]["pooled_60_episode_descriptive"][key] for method in METHODS]
    bars = ax.bar(x, values, color=[COLORS[method] for method in METHODS], alpha=0.30, width=0.55)
    for index, method in enumerate(METHODS):
        seed_values = [row[key] for row in per_method[method]["per_training_seed"]]
        jitter = rng.uniform(-0.06, 0.06, size=len(seed_values))
        ax.scatter(index + jitter, seed_values, color=COLORS[method], s=52, zorder=4, edgecolor="white", linewidth=0.5)
        label = f"{values[index]:.1%}" if percentage else f"{values[index]:,.2f}"
        ax.text(index, max([values[index], *seed_values]), label, ha="center", va="bottom", fontweight="bold", color=COLORS[method])
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x, [LABELS[method] for method in METHODS])
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.22)
    if percentage:
        ax.set_ylim(0, max(0.6, max(values) * 1.35))
fig.text(0.5, 0.015, "Fresh fixed seed pairs; three training seeds × 20 episodes per method (120 episodes). Points show training seeds; bars show pooled descriptive results.", ha="center", fontsize=10, color="#4B5563")
fig.tight_layout(rect=[0, 0.045, 1, 0.95])
fig.savefig(RUNS_DIR / "candidate_confirmation_summary.png", dpi=180, bbox_inches="tight")
plt.close(fig)

print(json.dumps({method: {"pooled": values["pooled_60_episode_descriptive"], "paired": values["paired_vs_stochastic_k1"], "per_seed_mean_returns": [row["return_mean"] for row in values["per_training_seed"]], "per_seed_early_rates": [row["early_termination_rate"] for row in values["per_training_seed"]], "per_seed_worst20": [row["worst_20pct_return_mean_cvar"] for row in values["per_training_seed"]]} for method, values in per_method.items()}, indent=2))
