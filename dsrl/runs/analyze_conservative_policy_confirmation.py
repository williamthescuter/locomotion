"""Analyze untouched-seed walking confirmation of conservative K4 selection."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--dose", choices=["100k", "400k"], default="100k")
args = parser.parse_args()
DOSE = args.dose
RUNS = Path(__file__).resolve().parent
OUT = RUNS / "conservative_policy_confirmation_100"
data = json.loads((OUT / f"{DOSE}_seed1.json").read_text(encoding="utf-8"))
verification = json.loads((RUNS / f"{DOSE}_seed1" / "pilot_verification.json").read_text(encoding="utf-8"))
assert data["checkpoint_sha256"] == verification["checkpoints"][0]["sha256"]
assert data["training_seed"] == 1
METHODS = ["stochastic_k1", "stochastic_k4", "stochastic_k4_conservative_0p5"]
LABELS = {"stochastic_k1": "K=1", "stochastic_k4": "K=4 min(Q)", "stochastic_k4_conservative_0p5": "K=4 conservative"}
COLORS = {"stochastic_k1": "#6B7280", "stochastic_k4": "#2563EB", "stochastic_k4_conservative_0p5": "#D97706"}
assert set(data["method_results"]) == set(METHODS)
for method in METHODS:
    rows = data["method_results"][method]["episodes_data"]
    assert len(rows) == 100
    assert [(r["env_seed"], r["policy_seed"]) for r in rows] == [(15100 + i, 28100 + i) for i in range(100)]


def metrics(method):
    rows = data["method_results"][method]["episodes_data"]
    returns = np.asarray([r["return"] for r in rows], dtype=np.float64)
    lengths = np.asarray([r["raw_steps"] for r in rows], dtype=np.int64)
    return {
        "episodes": len(rows),
        "return_mean": float(returns.mean()),
        "return_std_sample": float(returns.std(ddof=1)),
        "early_termination_rate": float((lengths < 1000).mean()),
        "early_termination_episodes": int((lengths < 1000).sum()),
        "worst_20pct_return_mean_cvar": float(np.sort(returns)[:20].mean()),
        "mean_action_selection_ms": float(np.mean([r["mean_action_selection_ms"] for r in rows])),
    }


def bootstrap(values, seed):
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(10000, len(values)))
    means = values[indices].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def contrast(left, right, seed):
    left_rows = data["method_results"][left]["episodes_data"]
    right_rows = data["method_results"][right]["episodes_data"]
    left_returns = np.asarray([r["return"] for r in left_rows])
    right_returns = np.asarray([r["return"] for r in right_rows])
    left_early = np.asarray([r["raw_steps"] < 1000 for r in left_rows], dtype=np.float64)
    right_early = np.asarray([r["raw_steps"] < 1000 for r in right_rows], dtype=np.float64)
    returns_delta = right_returns - left_returns
    early_delta = right_early - left_early
    return {
        "right_minus_left": right + " minus " + left,
        "return_mean_change": float(returns_delta.mean()),
        "return_change_bootstrap_95pct_ci": bootstrap(returns_delta, seed),
        "early_termination_rate_change": float(early_delta.mean()),
        "early_termination_change_bootstrap_95pct_ci": bootstrap(early_delta, seed + 1),
        "return_improved_episodes": int((returns_delta > 1e-4).sum()),
        "return_worsened_episodes": int((returns_delta < -1e-4).sum()),
        "early_terminations_prevented": int((early_delta == -1).sum()),
        "early_terminations_induced": int((early_delta == 1).sum()),
    }

per_method = {method: metrics(method) for method in METHODS}
contrasts = {
    "k4_vs_k1": contrast("stochastic_k1", "stochastic_k4", 6100),
    "conservative_vs_k1": contrast("stochastic_k1", "stochastic_k4_conservative_0p5", 6200),
    "conservative_vs_k4": contrast("stochastic_k4", "stochastic_k4_conservative_0p5", 6300),
}
report = {
    "scope": f"Untouched-seed 100-episode paired walking confirmation of conservative K4 on the {DOSE} seed1 model",
    "validation": {
        "training_dose": DOSE,
        "training_seed": 1,
        "checkpoint_sha256": data["checkpoint_sha256"],
        "episodes_per_method": 100,
        "total_episodes": 300,
        "fresh_seed_pairs": "env=15100..15199; policy=28100..28199",
        "same_seed_pairs_across_methods": True,
        "rule_frozen_before_this_evaluation": "min(Q1,Q2) - 0.5*abs(Q1-Q2), selected on disjoint development states",
    },
    "per_method": per_method,
    "paired_contrasts": contrasts,
    "guardrails": [
        "One training seed and 100 evaluation seed pairs per method; not 100 independently trained models.",
        "Early termination is an environment episode-ending proxy, not a separately annotated video fall label.",
        "Bootstrap intervals describe evaluation-seed variability and do not establish cross-training-seed significance.",
        "Both K4 interventions are added at inference time and are not original DSRL deployment steps.",
    ],
}
(OUT / f"conservative_policy_confirmation_{DOSE}_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
with (OUT / f"conservative_policy_confirmation_{DOSE}_episodes.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["method", "episode_index", "env_seed", "policy_seed", "return", "raw_steps", "early_termination", "mean_action_selection_ms"])
    for method in METHODS:
        for row in data["method_results"][method]["episodes_data"]:
            writer.writerow([method, row["episode_index"], row["env_seed"], row["policy_seed"], row["return"], row["raw_steps"], row["raw_steps"] < 1000, row["mean_action_selection_ms"]])

plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(15, 9))
fig.suptitle(f"Conservative critic selection — {DOSE} untouched-seed walking test", fontsize=18, fontweight="bold", y=0.985)
x = np.arange(3)
panels = [
    ("return_mean", "A. Mean episode return", "Return (higher is better)", False),
    ("early_termination_rate", "B. Early-termination rate", "Rate (lower is better)", True),
    ("worst_20pct_return_mean_cvar", "C. Worst-20% mean return", "Return (higher is better)", False),
    ("mean_action_selection_ms", "D. Action-selection time", "Milliseconds per action block", False),
]
for ax, (key, title, ylabel, percentage) in zip(axes.flat, panels):
    values = [per_method[method][key] for method in METHODS]
    bars = ax.bar(x, values, color=[COLORS[m] for m in METHODS], alpha=0.48, width=0.62)
    for bar, value in zip(bars, values):
        label = f"{value:.1%}" if percentage else f"{value:,.1f}"
        ax.text(bar.get_x() + bar.get_width() / 2, value, label, ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x, [LABELS[m] for m in METHODS])
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.20)
    if percentage:
        ax.set_ylim(0, min(1.0, max(0.65, max(values) * 1.35)))
fig.text(0.5, 0.015, f"{DOSE} model; 100 untouched fixed seed pairs per method; 300 episodes total. Paired contrasts and uncertainty intervals are in the JSON report.", ha="center", fontsize=10, color="#4B5563")
fig.tight_layout(rect=[0, 0.045, 1, 0.95])
fig.savefig(OUT / f"conservative_policy_confirmation_{DOSE}_summary.png", dpi=180, bbox_inches="tight")
plt.close(fig)
print(json.dumps(report, indent=2))
