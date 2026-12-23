"""Analyze the preregistered fixed-critic, fixed-replay actor-dose ablation."""
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUNS = Path(__file__).resolve().parent
ROOT = RUNS / "actor_dose_multiseed"
OUT = ROOT / "analysis"
SEEDS = [2, 3, 4]
MODELS = ["source_0", "actor_50k", "actor_200k"]
METHODS = ["stochastic_k1", "stochastic_k4"]
DOSES = [0, 50000, 200000]
LABELS = {"source_0": "0 (source)", "actor_50k": "50k", "actor_200k": "200k"}
N_BOOTSTRAP = 10000
T975_DF2 = 4.302652729911275

protocol = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
assert protocol["status"] == "fixed_before_training"
assert protocol["independent_training_seeds"] == SEEDS
assert protocol["actor_optimization"]["doses"] == DOSES
assert protocol["evaluation"]["full_episodes"]["environment_seeds"] == "53000..53099"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def bootstrap(values, seed):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(N_BOOTSTRAP, len(values)))
    means = values[indices].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def policy_summary(data, method):
    rows = data["method_results"][method]["episodes_data"]
    returns = np.asarray([row["return"] for row in rows], dtype=np.float64)
    early = np.asarray([row["raw_steps"] < 1000 for row in rows], dtype=np.float64)
    return {
        "episodes": len(rows),
        "return_mean": float(returns.mean()),
        "return_median": float(np.median(returns)),
        "return_std": float(returns.std(ddof=1)),
        "early_termination_rate": float(early.mean()),
        "early_termination_episodes": int(early.sum()),
        "worst_20pct_return_mean": float(np.sort(returns)[:20].mean()),
    }


policies = {seed: {} for seed in SEEDS}
training = {}
validation = {}
for seed in SEEDS:
    seed_root = ROOT / f"seed{seed}"
    training[seed] = load_json(seed_root / "training" / "actor_dose_manifest.json")
    validation[str(seed)] = load_json(seed_root / "seed_validation.json")
    manifest = training[seed]
    assert manifest["seed"] == seed
    assert manifest["actor_doses"] == DOSES
    assert manifest["actor_updates_completed"] == 200000
    assert manifest["official_critic_updates_added"] == 0
    assert manifest["new_environment_interactions"] == 0
    assert manifest["replay_unchanged"] is True
    assert all(manifest["unchanged"][key] for key in manifest["frozen"] if key != "replay_buffer")
    assert not manifest["unchanged"]["actor"]
    assert not manifest["unchanged"]["actor_optimizer"]
    assert validation[str(seed)]["passed"] is True
    expected_hashes = {
        "source_0": manifest["source_checkpoint_sha256"],
        "actor_50k": manifest["checkpoints"]["50000"]["sha256"],
        "actor_200k": manifest["checkpoints"]["200000"]["sha256"],
    }
    for model in MODELS:
        policies[seed][model] = load_json(seed_root / "evaluation" / f"{model}_policy.json")
        data = policies[seed][model]
        assert data["training_seed"] == seed
        assert data["checkpoint_sha256"] == expected_hashes[model]
        for method in METHODS:
            rows = data["method_results"][method]["episodes_data"]
            assert len(rows) == 100
            assert [(row["env_seed"], row["policy_seed"]) for row in rows] == [
                (53000 + index, 64000 + index) for index in range(100)
            ]


def policy_contrast(seed, left_model, left_method, right_model, right_method, random_seed):
    left = policies[seed][left_model]["method_results"][left_method]["episodes_data"]
    right = policies[seed][right_model]["method_results"][right_method]["episodes_data"]
    return_delta = np.asarray([b["return"] - a["return"] for a, b in zip(left, right)], dtype=np.float64)
    early_delta = np.asarray(
        [(b["raw_steps"] < 1000) - (a["raw_steps"] < 1000) for a, b in zip(left, right)],
        dtype=np.float64,
    )
    return {
        "left": f"{left_model}/{left_method}",
        "right": f"{right_model}/{right_method}",
        "return_mean_change": float(return_delta.mean()),
        "return_change_evaluation_bootstrap_95pct_ci": bootstrap(return_delta, random_seed),
        "early_termination_rate_change": float(early_delta.mean()),
        "early_termination_change_evaluation_bootstrap_95pct_ci": bootstrap(early_delta, random_seed + 1),
        "return_improved_episodes": int((return_delta > 1e-4).sum()),
        "return_worsened_episodes": int((return_delta < -1e-4).sum()),
    }


per_seed = {}
for seed_index, seed in enumerate(SEEDS):
    model_metrics = {
        model: {method: policy_summary(policies[seed][model], method) for method in METHODS}
        for model in MODELS
    }
    k1_means = [model_metrics[model]["stochastic_k1"]["return_mean"] for model in MODELS]
    per_seed[str(seed)] = {
        "policy_per_model": model_metrics,
        "k1_monotonic_nondecreasing_across_doses": bool(k1_means[0] <= k1_means[1] <= k1_means[2]),
        "policy_contrasts": {
            "primary_actor200k_k1_minus_source_k1": policy_contrast(
                seed, "source_0", "stochastic_k1", "actor_200k", "stochastic_k1", 71000 + seed_index * 100
            ),
            "actor50k_k1_minus_source_k1": policy_contrast(
                seed, "source_0", "stochastic_k1", "actor_50k", "stochastic_k1", 71100 + seed_index * 100
            ),
            "actor200k_k1_minus_actor50k_k1": policy_contrast(
                seed, "actor_50k", "stochastic_k1", "actor_200k", "stochastic_k1", 71200 + seed_index * 100
            ),
            "actor50k_k4_minus_source_k4": policy_contrast(
                seed, "source_0", "stochastic_k4", "actor_50k", "stochastic_k4", 71300 + seed_index * 100
            ),
            "actor200k_k4_minus_source_k4": policy_contrast(
                seed, "source_0", "stochastic_k4", "actor_200k", "stochastic_k4", 71400 + seed_index * 100
            ),
        },
    }


def cross_seed(values):
    values = np.asarray(values, dtype=np.float64)
    mean = float(values.mean())
    std = float(values.std(ddof=1))
    half_width = T975_DF2 * std / math.sqrt(len(values))
    return {
        "training_seeds": SEEDS,
        "per_seed": [float(value) for value in values],
        "mean": mean,
        "min": float(values.min()),
        "max": float(values.max()),
        "sample_std": std,
        "descriptive_student_t_95pct_ci_df2": [mean - half_width, mean + half_width],
        "positive_seeds": int((values > 0).sum()),
        "negative_seeds": int((values < 0).sum()),
        "zero_seeds": int((values == 0).sum()),
    }


def contrast_values(name, metric):
    return [per_seed[str(seed)]["policy_contrasts"][name][metric] for seed in SEEDS]


cross_seed_summary = {}
for name in per_seed["2"]["policy_contrasts"]:
    cross_seed_summary[f"{name}_return"] = cross_seed(contrast_values(name, "return_mean_change"))
    cross_seed_summary[f"{name}_early_termination_rate"] = cross_seed(
        contrast_values(name, "early_termination_rate_change")
    )

OUT.mkdir(parents=True, exist_ok=False)
report = {
    "scope": "Preregistered three-seed fixed-critic fixed-replay noise-actor dose ablation",
    "protocol_version": protocol["protocol_version"],
    "experimental_unit": "Independent training seed",
    "actor_doses": DOSES,
    "total_policy_episodes": 1800,
    "new_environment_interactions_during_actor_training": 0,
    "validation": validation,
    "training": {
        str(seed): {
            "source_checkpoint_sha256": training[seed]["source_checkpoint_sha256"],
            "checkpoint_sha256": {
                dose: values["sha256"] for dose, values in training[seed]["checkpoints"].items()
            },
            "initial_replay_file_sha256": training[seed]["initial_replay_file_sha256"],
            "elapsed_seconds": training[seed]["elapsed_seconds"],
        }
        for seed in SEEDS
    },
    "per_seed": per_seed,
    "k1_monotonic_nondecreasing_seed_count": sum(
        per_seed[str(seed)]["k1_monotonic_nondecreasing_across_doses"] for seed in SEEDS
    ),
    "cross_seed": cross_seed_summary,
    "interpretation_guardrails": protocol["guardrails"] + [
        "Three training seeds remain a small replication sample.",
        "Episode bootstrap intervals describe evaluation variability, not training-seed uncertainty.",
        "The cross-seed Student-t interval is descriptive with only df=2.",
    ],
}
(OUT / "actor_dose_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

with (OUT / "actor_dose_policy_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow([
        "training_seed", "model", "actor_updates", "method", "return_mean", "return_median",
        "early_termination_rate", "worst_20pct_return_mean",
    ])
    for seed in SEEDS:
        for model, dose in zip(MODELS, DOSES):
            for method in METHODS:
                row = per_seed[str(seed)]["policy_per_model"][model][method]
                writer.writerow([
                    seed, model, dose, method, row["return_mean"], row["return_median"],
                    row["early_termination_rate"], row["worst_20pct_return_mean"],
                ])

with (OUT / "actor_dose_contrasts.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow([
        "training_seed", "contrast", "return_change", "return_eval_ci_low", "return_eval_ci_high",
        "early_termination_change", "early_eval_ci_low", "early_eval_ci_high",
    ])
    for seed in SEEDS:
        for name, row in per_seed[str(seed)]["policy_contrasts"].items():
            writer.writerow([
                seed, name, row["return_mean_change"], *row["return_change_evaluation_bootstrap_95pct_ci"],
                row["early_termination_rate_change"], *row["early_termination_change_evaluation_bootstrap_95pct_ci"],
            ])

plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle("Noise-actor dose with critics and replay fixed", fontsize=18, fontweight="bold", y=0.98)
colors = ["#D97706", "#2563EB", "#059669"]
for seed, color in zip(SEEDS, colors):
    values = [per_seed[str(seed)]["policy_per_model"][model]["stochastic_k1"]["return_mean"] for model in MODELS]
    axes[0].plot(np.asarray(DOSES) / 1000, values, marker="o", linewidth=2, label=f"Seed {seed}", color=color)
mean_values = [
    np.mean([per_seed[str(seed)]["policy_per_model"][model]["stochastic_k1"]["return_mean"] for seed in SEEDS])
    for model in MODELS
]
axes[0].plot(np.asarray(DOSES) / 1000, mean_values, marker="o", linewidth=3.5, color="#111827", label="Three-seed mean")
axes[0].set_title("A. Original DSRL deployment (K=1)", fontweight="bold")
axes[0].set_xlabel("Additional actor gradient updates (thousands)")
axes[0].set_ylabel("Mean return")
axes[0].set_xticks(np.asarray(DOSES) / 1000, ["0", "50", "200"])
axes[0].legend()
axes[0].spines[["top", "right"]].set_visible(False)
for seed, color in zip(SEEDS, colors):
    values = [100 * per_seed[str(seed)]["policy_per_model"][model]["stochastic_k1"]["early_termination_rate"] for model in MODELS]
    axes[1].plot(np.asarray(DOSES) / 1000, values, marker="o", linewidth=2, label=f"Seed {seed}", color=color)
axes[1].set_title("B. K=1 early-termination rate", fontweight="bold")
axes[1].set_xlabel("Additional actor gradient updates (thousands)")
axes[1].set_ylabel("Early termination (%)")
axes[1].set_xticks(np.asarray(DOSES) / 1000, ["0", "50", "200"])
axes[1].spines[["top", "right"]].set_visible(False)
fig.text(0.5, 0.015, "Same 100 environment/policy seed pairs per point. Training seed—not episode—is the independent experimental unit.", ha="center", fontsize=10, color="#4B5563")
fig.tight_layout(rect=[0, 0.06, 1, 0.92])
fig.savefig(OUT / "actor_dose_response.png", dpi=180, bbox_inches="tight")
plt.close(fig)

primary_name = "primary_actor200k_k1_minus_source_k1"
primary = contrast_values(primary_name, "return_mean_change")
primary_early = contrast_values(primary_name, "early_termination_rate_change")
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle("Primary contrast: actor 200k minus source (K=1)", fontsize=18, fontweight="bold", y=0.98)
x = np.arange(3)
for ax, values, interval_key, title, ylabel, scale in (
    (axes[0], primary, "return_change_evaluation_bootstrap_95pct_ci", "A. Mean return change", "Return difference", 1.0),
    (axes[1], primary_early, "early_termination_change_evaluation_bootstrap_95pct_ci", "B. Early-termination change", "Percentage-point difference", 100.0),
):
    means = np.asarray(values) * scale
    intervals = [
        per_seed[str(seed)]["policy_contrasts"][primary_name][interval_key] for seed in SEEDS
    ]
    lows = np.asarray([interval[0] for interval in intervals]) * scale
    highs = np.asarray([interval[1] for interval in intervals]) * scale
    errors = np.vstack([means - lows, highs - means])
    bars = ax.bar(x, means, yerr=errors, capsize=6, color=colors, alpha=0.5, width=0.62)
    ax.axhline(0, color="#111827", linestyle="--", linewidth=1.2)
    for bar, value in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:+.1f}", ha="center", va="bottom" if value >= 0 else "top", fontweight="bold")
    ax.set_xticks(x, [f"Seed {seed}" for seed in SEEDS])
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.25)
fig.text(0.5, 0.015, "Error bars describe paired evaluation variability within each training seed, not cross-seed significance.", ha="center", fontsize=10, color="#4B5563")
fig.tight_layout(rect=[0, 0.06, 1, 0.92])
fig.savefig(OUT / "actor_dose_primary_contrasts.png", dpi=180, bbox_inches="tight")
plt.close(fig)

print(json.dumps({
    "cross_seed": cross_seed_summary,
    "k1_monotonic_nondecreasing_seed_count": report["k1_monotonic_nondecreasing_seed_count"],
    "output": str(OUT),
}, indent=2))
