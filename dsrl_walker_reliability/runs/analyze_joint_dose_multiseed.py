"""Analyze official joint versus actor-only fixed-replay dose continuation."""
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUNS = Path(__file__).resolve().parent
ACTOR_ROOT = RUNS / "actor_dose_multiseed"
JOINT_ROOT = RUNS / "joint_dose_multiseed"
OUT = JOINT_ROOT / "analysis"
SEEDS = [2, 3, 4]
MODELS = ["source_0", "actor_50k", "actor_200k", "joint_50k", "joint_200k"]
DOSES = [0, 50000, 200000, 50000, 200000]
METHODS = ["stochastic_k1", "stochastic_k4"]
N_BOOTSTRAP = 10000
T975_DF2 = 4.302652729911275

protocol = json.loads((JOINT_ROOT / "protocol.json").read_text(encoding="utf-8"))
assert protocol["status"] == "fixed_before_training"
assert protocol["independent_training_seeds"] == SEEDS
assert protocol["joint_optimization"]["doses"] == [0, 50000, 200000]
assert protocol["primary_endpoint"].endswith("joint_200k minus actor_200k")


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
    actor_manifest = load_json(ACTOR_ROOT / f"seed{seed}" / "training" / "actor_dose_manifest.json")
    joint_manifest = load_json(JOINT_ROOT / f"seed{seed}" / "training" / "joint_dose_manifest.json")
    actor_validation = load_json(ACTOR_ROOT / f"seed{seed}" / "seed_validation.json")
    joint_validation = load_json(JOINT_ROOT / f"seed{seed}" / "seed_validation.json")
    assert actor_validation["passed"] is True and joint_validation["passed"] is True
    assert actor_manifest["source_checkpoint_sha256"] == joint_manifest["source_checkpoint_sha256"]
    assert actor_manifest["initial_replay_file_sha256"] == joint_manifest["initial_replay_file_sha256"]
    assert actor_manifest["new_environment_interactions"] == 0
    assert joint_manifest["new_environment_interactions"] == 0
    assert joint_manifest["actor_updates_completed"] == 200000
    assert joint_manifest["official_action_critic_updates_added"] == 200000
    assert joint_manifest["noise_critic_updates_added"] == 100000
    assert joint_manifest["replay_unchanged"] is True
    assert all(not joint_manifest["unchanged"][key] for key in joint_manifest["updated"])
    training[str(seed)] = {"actor": actor_manifest, "joint": joint_manifest}
    validation[str(seed)] = {"actor": actor_validation, "joint": joint_validation}
    expected_hashes = {
        "source_0": actor_manifest["source_checkpoint_sha256"],
        "actor_50k": actor_manifest["checkpoints"]["50000"]["sha256"],
        "actor_200k": actor_manifest["checkpoints"]["200000"]["sha256"],
        "joint_50k": joint_manifest["checkpoints"]["50000"]["sha256"],
        "joint_200k": joint_manifest["checkpoints"]["200000"]["sha256"],
    }
    for model in MODELS:
        root = ACTOR_ROOT if model.startswith("source") or model.startswith("actor") else JOINT_ROOT
        data = load_json(root / f"seed{seed}" / "evaluation" / f"{model}_policy.json")
        policies[seed][model] = data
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


contrast_specs = {
    "primary_joint200k_k1_minus_actor200k_k1": ("actor_200k", "stochastic_k1", "joint_200k", "stochastic_k1"),
    "joint200k_k1_minus_source_k1": ("source_0", "stochastic_k1", "joint_200k", "stochastic_k1"),
    "joint50k_k1_minus_actor50k_k1": ("actor_50k", "stochastic_k1", "joint_50k", "stochastic_k1"),
    "joint50k_k1_minus_source_k1": ("source_0", "stochastic_k1", "joint_50k", "stochastic_k1"),
    "actor200k_k1_minus_source_k1": ("source_0", "stochastic_k1", "actor_200k", "stochastic_k1"),
    "joint200k_k4_minus_actor200k_k4": ("actor_200k", "stochastic_k4", "joint_200k", "stochastic_k4"),
    "joint200k_k4_minus_source_k4": ("source_0", "stochastic_k4", "joint_200k", "stochastic_k4"),
}
per_seed = {}
for seed_index, seed in enumerate(SEEDS):
    model_metrics = {
        model: {method: policy_summary(policies[seed][model], method) for method in METHODS}
        for model in MODELS
    }
    contrasts = {}
    for contrast_index, (name, spec) in enumerate(contrast_specs.items()):
        contrasts[name] = policy_contrast(
            seed, *spec, 81000 + seed_index * 1000 + contrast_index * 100
        )
    per_seed[str(seed)] = {"policy_per_model": model_metrics, "policy_contrasts": contrasts}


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
    }


def contrast_values(name, metric):
    return [per_seed[str(seed)]["policy_contrasts"][name][metric] for seed in SEEDS]


cross_seed_summary = {}
for name in contrast_specs:
    cross_seed_summary[f"{name}_return"] = cross_seed(contrast_values(name, "return_mean_change"))
    cross_seed_summary[f"{name}_early_termination_rate"] = cross_seed(
        contrast_values(name, "early_termination_rate_change")
    )

OUT.mkdir(parents=True, exist_ok=False)
report = {
    "scope": "Preregistered three-seed official joint versus actor-only fixed-replay dose control",
    "protocol_version": protocol["protocol_version"],
    "experimental_unit": "Independent training seed",
    "doses": [0, 50000, 200000],
    "new_policy_episodes": 1200,
    "new_environment_interactions_during_training": 0,
    "validation": validation,
    "per_seed": per_seed,
    "cross_seed": cross_seed_summary,
    "interpretation_guardrails": protocol["guardrails"] + [
        "Three training seeds remain a small replication sample",
        "Episode bootstrap intervals describe evaluation variability, not training-seed uncertainty",
        "The cross-seed Student-t interval is descriptive with only df=2",
    ],
}
(OUT / "joint_dose_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

with (OUT / "joint_dose_policy_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["training_seed", "model", "actor_updates", "method", "return_mean", "return_median", "early_termination_rate", "worst_20pct_return_mean"])
    for seed in SEEDS:
        for model, dose in zip(MODELS, DOSES):
            for method in METHODS:
                row = per_seed[str(seed)]["policy_per_model"][model][method]
                writer.writerow([seed, model, dose, method, row["return_mean"], row["return_median"], row["early_termination_rate"], row["worst_20pct_return_mean"]])

with (OUT / "joint_dose_contrasts.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["training_seed", "contrast", "return_change", "return_eval_ci_low", "return_eval_ci_high", "early_termination_change", "early_eval_ci_low", "early_eval_ci_high"])
    for seed in SEEDS:
        for name, row in per_seed[str(seed)]["policy_contrasts"].items():
            writer.writerow([seed, name, row["return_mean_change"], *row["return_change_evaluation_bootstrap_95pct_ci"], row["early_termination_rate_change"], *row["early_termination_change_evaluation_bootstrap_95pct_ci"]])

plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle("Official joint optimization versus actor-only optimization (K=1)", fontsize=18, fontweight="bold", y=0.98)
x = np.arange(2)
for arm, models, color, marker in (
    ("Actor-only", ["actor_50k", "actor_200k"], "#A14E3C", "o"),
    ("Official joint", ["joint_50k", "joint_200k"], "#187B67", "s"),
):
    per_arm_seed = []
    for seed in SEEDS:
        source_return = per_seed[str(seed)]["policy_per_model"]["source_0"]["stochastic_k1"]["return_mean"]
        values = [per_seed[str(seed)]["policy_per_model"][model]["stochastic_k1"]["return_mean"] - source_return for model in models]
        per_arm_seed.append(values)
        axes[0].scatter(x + (seed - 3) * 0.035, values, color=color, alpha=0.35, s=34)
    mean_values = np.asarray(per_arm_seed).mean(axis=0)
    axes[0].plot(x, mean_values, marker=marker, linewidth=2.8, markersize=8, color=color, label=arm)
axes[0].axhline(0, color="#555555", linewidth=1, linestyle="--")
axes[0].set_title("A. Return change from each seed's source", fontweight="bold")
axes[0].set_xlabel("Additional actor updates")
axes[0].set_ylabel("Mean return difference")
axes[0].set_xticks(x, ["50k", "200k"])
axes[0].legend()
axes[0].spines[["top", "right"]].set_visible(False)

primary_name = "primary_joint200k_k1_minus_actor200k_k1"
primary = np.asarray(contrast_values(primary_name, "return_mean_change"))
intervals = [per_seed[str(seed)]["policy_contrasts"][primary_name]["return_change_evaluation_bootstrap_95pct_ci"] for seed in SEEDS]
lows = np.asarray([interval[0] for interval in intervals])
highs = np.asarray([interval[1] for interval in intervals])
errors = np.vstack([primary - lows, highs - primary])
colors = ["#E3AC62", "#7E9FDF", "#62BBA4"]
bars = axes[1].bar(np.arange(3), primary, yerr=errors, capsize=6, color=colors, alpha=0.75, width=0.62)
axes[1].axhline(0, color="#333333", linewidth=1, linestyle="--")
for bar, value in zip(bars, primary):
    axes[1].annotate(f"{value:+.1f}", (bar.get_x() + bar.get_width() / 2, value), xytext=(0, 5 if value >= 0 else -16), textcoords="offset points", ha="center", fontweight="bold")
axes[1].set_title("B. Primary: joint 200k minus actor 200k", fontweight="bold")
axes[1].set_ylabel("Mean return difference")
axes[1].set_xticks(np.arange(3), ["Seed 2", "Seed 3", "Seed 4"])
axes[1].spines[["top", "right"]].set_visible(False)
fig.text(0.5, 0.015, "Same 100 environment/policy seed pairs per comparison. Episode error bars are paired-evaluation bootstrap intervals, not cross-seed significance.", ha="center", fontsize=10, color="#4B5563")
fig.tight_layout(rect=[0, 0.06, 1, 0.92])
fig.savefig(OUT / "joint_dose_primary.png", dpi=180, bbox_inches="tight")
plt.close(fig)

lines = [
    "# Official joint-dose control findings",
    "",
    "This experiment used the unmodified official DSRL training path on the same fixed 8,004-transition replay files as the actor-only experiment. No new environment interactions or checkpoint replacement occurred.",
    "",
    "## K=1 mean return by model",
    "",
    "| Model | Seed 2 | Seed 3 | Seed 4 | Mean across seeds |",
    "|---|---:|---:|---:|---:|",
]
for model in MODELS:
    values = [per_seed[str(seed)]["policy_per_model"][model]["stochastic_k1"]["return_mean"] for seed in SEEDS]
    lines.append(f"| {model} | " + " | ".join(f"{value:.2f}" for value in values) + f" | {np.mean(values):.2f} |")
lines.extend([
    "",
    "## Prespecified contrasts",
    "",
    "| Contrast | Per-seed return changes | Mean | Descriptive 95% interval | Positive seeds |",
    "|---|---|---:|---:|---:|",
])
for name in contrast_specs:
    summary = cross_seed_summary[f"{name}_return"]
    lines.append(f"| {name} | " + ", ".join(f"{value:+.2f}" for value in summary["per_seed"]) + f" | {summary['mean']:+.2f} | [{summary['descriptive_student_t_95pct_ci_df2'][0]:+.2f}, {summary['descriptive_student_t_95pct_ci_df2'][1]:+.2f}] | {summary['positive_seeds']} / 3 |")
lines.extend([
    "",
    "## Interpretation limits",
    "",
    "These are descriptive three-seed results on shortened-training MuJoCo Walker2D checkpoints. The joint arm uses official co-updates but still has no fresh environment data. Results do not establish a unique causal mechanism, full online DSRL behavior, real-robot performance, or strong population-level statistical guarantees.",
    "",
])
(OUT / "Joint_Dose_Findings.md").write_text("\n".join(lines), encoding="utf-8")
print(json.dumps({"output": str(OUT), "seeds": SEEDS, "new_policy_episodes": 1200, "primary_per_seed": primary.tolist(), "primary_mean": float(primary.mean())}, indent=2))
