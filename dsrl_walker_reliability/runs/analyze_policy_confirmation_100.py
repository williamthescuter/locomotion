"""Analyze the 100-episode fresh-seed policy confirmation for both dose models."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUNS_DIR = Path(__file__).resolve().parent
CONFIRM_DIR = RUNS_DIR / "policy_confirmation_100"
DOSES = ["100k", "400k"]
METHODS = ["stochastic_k1", "stochastic_k4"]
LABELS = {"stochastic_k1": "K=1", "stochastic_k4": "K=4 critic-selected"}
COLORS = {"stochastic_k1": "#6B7280", "stochastic_k4": "#2563EB"}

models = {dose: json.loads((CONFIRM_DIR / f"{dose}_seed1.json").read_text(encoding="utf-8")) for dose in DOSES}
original_training = json.loads((RUNS_DIR / "100k_seed1" / "pilot_verification.json").read_text(encoding="utf-8"))
extended_training = json.loads((RUNS_DIR / "400k_seed1" / "pilot_verification.json").read_text(encoding="utf-8"))
assert models["100k"]["checkpoint_sha256"] == original_training["checkpoints"][0]["sha256"]
assert models["400k"]["checkpoint_sha256"] == extended_training["checkpoints"][0]["sha256"]
for data in models.values():
    assert data["training_seed"] == 1
    assert set(data["method_results"]) == set(METHODS)
    for method in METHODS:
        rows = data["method_results"][method]["episodes_data"]
        assert len(rows) == 100
        assert [(row["env_seed"], row["policy_seed"]) for row in rows] == [(14000 + i, 26000 + i) for i in range(100)]


def metrics(rows):
    returns = np.asarray([row["return"] for row in rows], dtype=np.float64)
    lengths = np.asarray([row["raw_steps"] for row in rows], dtype=np.int64)
    return {
        "episodes": len(rows),
        "return_mean": float(returns.mean()),
        "return_std_sample": float(returns.std(ddof=1)),
        "early_termination_rate": float((lengths < 1000).mean()),
        "early_termination_episodes": int((lengths < 1000).sum()),
        "worst_20pct_return_mean_cvar": float(np.sort(returns)[:20].mean()),
        "mean_action_selection_ms": float(np.mean([row["mean_action_selection_ms"] for row in rows])),
    }


def bootstrap_ci(values, seed):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(10000, len(values)))
    means = values[indices].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def changes(old_rows, new_rows, seed):
    old_returns = np.asarray([row["return"] for row in old_rows])
    new_returns = np.asarray([row["return"] for row in new_rows])
    old_early = np.asarray([row["raw_steps"] < 1000 for row in old_rows], dtype=np.float64)
    new_early = np.asarray([row["raw_steps"] < 1000 for row in new_rows], dtype=np.float64)
    return_delta = new_returns - old_returns
    early_delta = new_early - old_early
    return {
        "return_mean_change": float(return_delta.mean()),
        "return_change_bootstrap_95pct_ci": bootstrap_ci(return_delta, seed),
        "early_termination_rate_change": float(early_delta.mean()),
        "early_termination_change_bootstrap_95pct_ci": bootstrap_ci(early_delta, seed + 1),
        "return_improved_episodes": int((return_delta > 1e-4).sum()),
        "return_worsened_episodes": int((return_delta < -1e-4).sum()),
        "early_terminations_prevented": int(((old_early == 1) & (new_early == 0)).sum()),
        "early_terminations_induced": int(((old_early == 0) & (new_early == 1)).sum()),
    }


per_group = {dose: {method: metrics(models[dose]["method_results"][method]["episodes_data"]) for method in METHODS} for dose in DOSES}
k4_vs_k1 = {}
for index, dose in enumerate(DOSES):
    k4_vs_k1[dose] = changes(
        models[dose]["method_results"]["stochastic_k1"]["episodes_data"],
        models[dose]["method_results"]["stochastic_k4"]["episodes_data"],
        5100 + index * 10,
    )
dose_change_k1 = changes(
    models["100k"]["method_results"]["stochastic_k1"]["episodes_data"],
    models["400k"]["method_results"]["stochastic_k1"]["episodes_data"],
    5200,
)

report = {
    "scope": "Fresh 100-episode paired confirmation for one seed-1 training-dose control and inference-time K=4 selection",
    "validation": {
        "training_seed": 1,
        "episodes_per_method_per_dose": 100,
        "total_episodes": 400,
        "fresh_seed_pairs": "env=14000..14099; policy=26000..26099",
        "same_seed_pairs_across_all_groups": True,
        "checkpoint_hashes_verified": True,
    },
    "per_group": per_group,
    "k4_minus_k1_by_dose": k4_vs_k1,
    "training_dose_400k_minus_100k_stochastic_k1": dose_change_k1,
    "guardrails": [
        "These are fresh evaluation seeds for one training seed, not 100 independent training runs.",
        "Early termination is the Walker environment's realized episode-ending proxy, not a separately annotated video-based fall label.",
        "Percentile bootstrap intervals describe evaluation-seed variability and do not establish cross-training-seed significance.",
        "K=4 selection is our added inference-time intervention, not an original DSRL deployment step.",
    ],
}
(CONFIRM_DIR / "policy_confirmation_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

with (CONFIRM_DIR / "policy_confirmation_episodes.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["dose", "method", "episode_index", "env_seed", "policy_seed", "return", "raw_steps", "early_termination", "mean_action_selection_ms"])
    for dose in DOSES:
        for method in METHODS:
            for row in models[dose]["method_results"][method]["episodes_data"]:
                writer.writerow([dose, method, row["episode_index"], row["env_seed"], row["policy_seed"], row["return"], row["raw_steps"], row["raw_steps"] < 1000, row["mean_action_selection_ms"]])

plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle("Fresh 100-episode policy confirmation — seed 1", fontsize=18, fontweight="bold", y=0.985)
x = np.arange(2)
panels = [
    ("return_mean", "A. Mean episode return", "Return (higher is better)", False),
    ("early_termination_rate", "B. Early-termination rate", "Rate (lower is better)", True),
    ("worst_20pct_return_mean_cvar", "C. Worst-20% mean return", "Return (higher is better)", False),
    ("mean_action_selection_ms", "D. Action-selection time", "Milliseconds per action block", False),
]
for ax, (key, title, ylabel, percentage) in zip(axes.flat, panels):
    width = 0.34
    for method_index, method in enumerate(METHODS):
        offset = (method_index - 0.5) * width
        values = [per_group[dose][method][key] for dose in DOSES]
        bars = ax.bar(x + offset, values, width, color=COLORS[method], alpha=0.42, label=LABELS[method])
        for bar, value in zip(bars, values):
            label = f"{value:.1%}" if percentage else f"{value:,.1f}"
            ax.text(bar.get_x() + bar.get_width() / 2, value, label, ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x, ["100k raw steps", "400k raw steps"])
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.20)
    if percentage:
        ax.set_ylim(0, min(1.0, max(0.65, max(per_group[dose][method][key] for dose in DOSES for method in METHODS) * 1.35)))
    ax.legend(loc="best", fontsize=9)
fig.text(0.5, 0.015, "100 new fixed seed pairs per group; 400 episodes total. Paired contrasts and uncertainty intervals are in the JSON report.", ha="center", fontsize=10, color="#4B5563")
fig.tight_layout(rect=[0, 0.045, 1, 0.95])
fig.savefig(CONFIRM_DIR / "policy_confirmation_summary.png", dpi=180, bbox_inches="tight")
plt.close(fig)
print(json.dumps(report, indent=2))
