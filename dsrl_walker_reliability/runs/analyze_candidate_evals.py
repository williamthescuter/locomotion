import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUNS_DIR = Path(__file__).resolve().parent
SEEDS = [1, 2, 3]
METHODS = ["stochastic_k1", "deterministic_k1", "stochastic_k4", "stochastic_k8"]
LABELS = {
    "stochastic_k1": "Stochastic\nK=1",
    "deterministic_k1": "Deterministic\nK=1",
    "stochastic_k4": "Critic selected\nK=4",
    "stochastic_k8": "Critic selected\nK=8",
}
COLORS = {
    "stochastic_k1": "#6B7280",
    "deterministic_k1": "#7C3AED",
    "stochastic_k4": "#2563EB",
    "stochastic_k8": "#059669",
}

models = {}
for seed in SEEDS:
    path = RUNS_DIR / f"candidate_eval_seed{seed}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["training_seed"] == seed
    assert set(data["method_results"]) == set(METHODS)
    baseline = json.loads((RUNS_DIR / f"100k_seed{seed}" / "fixed_eval_20.json").read_text(encoding="utf-8"))
    assert data["checkpoint_sha256"] == baseline["checkpoint_sha256"]
    for method in METHODS:
        method_data = data["method_results"][method]
        assert len(method_data["episodes_data"]) == 20
        seeds = [(r["env_seed"], r["policy_seed"]) for r in method_data["episodes_data"]]
        assert seeds == [(10000 + i, 20000 + i) for i in range(20)]
    models[seed] = data

per_method = {}
for method in METHODS:
    seed_records = []
    all_returns = []
    all_lengths = []
    all_episode_rows = []
    for seed in SEEDS:
        method_data = models[seed]["method_results"][method]
        rows = method_data["episodes_data"]
        returns = np.array([r["return"] for r in rows], dtype=np.float64)
        lengths = np.array([r["raw_steps"] for r in rows], dtype=np.int64)
        all_returns.append(returns)
        all_lengths.append(lengths)
        all_episode_rows.extend([(seed, r) for r in rows])
        seed_records.append({
            "training_seed": seed,
            "return_mean": float(returns.mean()),
            "return_median": float(np.median(returns)),
            "return_min": float(returns.min()),
            "worst_20pct_return_mean_cvar": float(np.sort(returns)[:math.ceil(len(returns) * 0.2)].mean()),
            "early_termination_rate": float((lengths < 1000).mean()),
            "early_termination_episodes": int((lengths < 1000).sum()),
            "full_length_episodes": int((lengths == 1000).sum()),
            "mean_action_selection_ms": float(np.mean([r["mean_action_selection_ms"] for r in rows])),
        })

    pooled_returns = np.concatenate(all_returns)
    pooled_lengths = np.concatenate(all_lengths)
    worst_count = math.ceil(len(pooled_returns) * 0.2)
    baseline_returns_by_seed = [
        np.array([r["return"] for r in models[seed]["method_results"]["stochastic_k1"]["episodes_data"]])
        for seed in SEEDS
    ]
    paired_differences = np.concatenate([
        returns - baseline_returns for returns, baseline_returns in zip(all_returns, baseline_returns_by_seed)
    ])
    baseline_lengths_by_seed = [
        np.array([r["raw_steps"] for r in models[seed]["method_results"]["stochastic_k1"]["episodes_data"]])
        for seed in SEEDS
    ]
    paired_length_differences = np.concatenate([
        lengths - baseline_lengths for lengths, baseline_lengths in zip(all_lengths, baseline_lengths_by_seed)
    ])
    baseline_early = np.concatenate([lengths < 1000 for lengths in baseline_lengths_by_seed])
    method_early = pooled_lengths < 1000
    per_method[method] = {
        "candidate_k": models[1]["method_results"][method]["candidate_k"],
        "actor_deterministic": models[1]["method_results"][method]["actor_deterministic"],
        "critic_selection": models[1]["method_results"][method]["critic_selection"],
        "per_training_seed": seed_records,
        "pooled_60_episode_descriptive": {
            "return_mean": float(pooled_returns.mean()),
            "return_std_sample": float(pooled_returns.std(ddof=1)),
            "return_median": float(np.median(pooled_returns)),
            "return_min": float(pooled_returns.min()),
            "return_max": float(pooled_returns.max()),
            "worst_20pct_return_mean_cvar": float(np.sort(pooled_returns)[:worst_count].mean()),
            "early_termination_rate": float((pooled_lengths < 1000).mean()),
            "early_termination_episodes": int((pooled_lengths < 1000).sum()),
            "full_length_episodes": int((pooled_lengths == 1000).sum()),
            "raw_length_mean": float(pooled_lengths.mean()),
            "mean_action_selection_ms": float(np.mean([
                r["mean_action_selection_ms"] for _, r in all_episode_rows
            ])),
        },
        "paired_vs_stochastic_k1": {
            "mean_return_difference": float(paired_differences.mean()),
            "median_return_difference": float(np.median(paired_differences)),
            "improved_episodes": int((paired_differences > 1e-4).sum()),
            "worsened_episodes": int((paired_differences < -1e-4).sum()),
            "unchanged_episodes": int((np.abs(paired_differences) <= 1e-4).sum()),
            "early_termination_rate_difference": float((method_early.astype(int) - baseline_early.astype(int)).mean()),
            "early_terminations_prevented": int((baseline_early & ~method_early).sum()),
            "early_terminations_induced": int((~baseline_early & method_early).sum()),
            "mean_raw_length_difference": float(paired_length_differences.mean()),
        },
    }

report = {
    "scope": "Development-set paired comparison of inference-time interventions; no retraining",
    "validation": {
        "three_training_seeds": SEEDS,
        "methods": METHODS,
        "episodes_per_method_per_seed": 20,
        "total_episodes": 240,
        "same_fixed_seed_pairs_across_all_methods": True,
        "checkpoint_hashes_match_original_training_runs": True,
        "five_step_replay_exact_on_repeated_gpu_runs": True,
        "five_step_replay_exact_on_repeated_cpu_runs": True,
        "one_episode_cross_script_replay_exact": True,
        "cross_device_note": "GPU and CPU traces differ only by small floating-point errors; formal comparisons use one device.",
    },
    "per_method": per_method,
    "selection_caution": "These 20 seed pairs were used for method development. Any selected intervention requires confirmation on fresh seed pairs.",
}
(RUNS_DIR / "candidate_selection_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

with (RUNS_DIR / "candidate_selection_paired_episodes.csv").open("w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["training_seed", "episode_index", "env_seed", "policy_seed", "method", "return", "raw_steps", "early_termination", "return_difference_vs_stochastic_k1", "mean_action_selection_ms"])
    for seed in SEEDS:
        baseline_rows = models[seed]["method_results"]["stochastic_k1"]["episodes_data"]
        for method in METHODS:
            rows = models[seed]["method_results"][method]["episodes_data"]
            for baseline_row, row in zip(baseline_rows, rows):
                writer.writerow([
                    seed,
                    row["episode_index"] + 1,
                    row["env_seed"],
                    row["policy_seed"],
                    method,
                    row["return"],
                    row["raw_steps"],
                    row["raw_steps"] < 1000,
                    row["return"] - baseline_row["return"],
                    row["mean_action_selection_ms"],
                ])

plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Inference-time critic selection — paired DSRL evaluation", fontsize=18, fontweight="bold", y=0.985)
x = np.arange(len(METHODS))
rng = np.random.default_rng(5)

panels = [
    ("return_mean", "A. Mean episode return", "Return (higher is better)", False),
    ("early_termination_rate", "B. Early-termination rate", "Rate (lower is better)", True),
    ("worst_20pct_return_mean_cvar", "C. Worst-20% mean return", "Return (higher is better)", False),
    ("mean_action_selection_ms", "D. Action-selection time", "Milliseconds per action block (lower is better)", False),
]

for ax, (key, title, ylabel, percentage) in zip(axes.flat, panels):
    pooled_values = [per_method[m]["pooled_60_episode_descriptive"][key] for m in METHODS]
    bars = ax.bar(x, pooled_values, color=[COLORS[m] for m in METHODS], alpha=0.30, width=0.62)
    for index, method in enumerate(METHODS):
        seed_values = [row[key] for row in per_method[method]["per_training_seed"]]
        jitter = rng.uniform(-0.08, 0.08, size=len(seed_values))
        ax.scatter(index + jitter, seed_values, color=COLORS[method], s=44, zorder=4, edgecolor="white", linewidth=0.5)
        value = pooled_values[index]
        label = f"{value:.1%}" if percentage else f"{value:,.2f}"
        ax.text(index, value, label, ha="center", va="bottom", fontweight="bold", color=COLORS[method])
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x, [LABELS[m] for m in METHODS])
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.18)
    if percentage:
        ax.set_ylim(0, max(0.6, max(pooled_values) * 1.35))

fig.text(
    0.5,
    0.015,
    "Three training seeds × 20 identical fixed test-seed pairs per method (240 episodes). "
    "Points show individual training seeds; bars show pooled descriptive results.",
    ha="center",
    fontsize=10,
    color="#4B5563",
)
fig.tight_layout(rect=[0, 0.045, 1, 0.95])
fig.savefig(RUNS_DIR / "candidate_selection_summary.png", dpi=180, bbox_inches="tight")
plt.close(fig)

print(json.dumps({
    method: {
        "pooled": values["pooled_60_episode_descriptive"],
        "paired": values["paired_vs_stochastic_k1"],
        "per_seed_mean_returns": [r["return_mean"] for r in values["per_training_seed"]],
        "per_seed_early_rates": [r["early_termination_rate"] for r in values["per_training_seed"]],
    }
    for method, values in per_method.items()
}, indent=2))
