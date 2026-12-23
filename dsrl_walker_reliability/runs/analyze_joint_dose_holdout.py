"""Compare original and preregistered holdout primary joint-dose contrasts."""
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUNS = Path(__file__).resolve().parent
ACTOR_ROOT = RUNS / "actor_dose_multiseed"
JOINT_ROOT = RUNS / "joint_dose_multiseed"
HOLDOUT_ROOT = RUNS / "joint_dose_holdout"
OUT = HOLDOUT_ROOT / "analysis"
SEEDS = [2, 3, 4]
N_BOOTSTRAP = 10000
T975_DF2 = 4.302652729911275

protocol = json.loads((HOLDOUT_ROOT / "protocol.json").read_text(encoding="utf-8"))
assert protocol["status"] == "fixed_before_joint_results_observed"
assert protocol["evaluation"]["new_full_episodes"] == 900
assert protocol["evaluation"]["environment_seeds"] == "73000..73099"
assert protocol["evaluation"]["policy_seeds"] == "74000..74099"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def bootstrap(values, seed):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(N_BOOTSTRAP, len(values)))
    means = values[indices].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def paired_contrast(actor_data, joint_data, env_start, policy_start, random_seed):
    actor_rows = actor_data["method_results"]["stochastic_k1"]["episodes_data"]
    joint_rows = joint_data["method_results"]["stochastic_k1"]["episodes_data"]
    assert len(actor_rows) == len(joint_rows) == 100
    expected = [(env_start + i, policy_start + i) for i in range(100)]
    assert [(row["env_seed"], row["policy_seed"]) for row in actor_rows] == expected
    assert [(row["env_seed"], row["policy_seed"]) for row in joint_rows] == expected
    return_delta = np.asarray([b["return"] - a["return"] for a, b in zip(actor_rows, joint_rows)], dtype=np.float64)
    early_delta = np.asarray(
        [(b["raw_steps"] < 1000) - (a["raw_steps"] < 1000) for a, b in zip(actor_rows, joint_rows)],
        dtype=np.float64,
    )
    return {
        "return_mean_change": float(return_delta.mean()),
        "return_change_evaluation_bootstrap_95pct_ci": bootstrap(return_delta, random_seed),
        "early_termination_rate_change": float(early_delta.mean()),
        "early_termination_change_evaluation_bootstrap_95pct_ci": bootstrap(early_delta, random_seed + 1),
        "return_improved_episodes": int((return_delta > 1e-4).sum()),
        "return_worsened_episodes": int((return_delta < -1e-4).sum()),
    }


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
    actor_manifest = load_json(ACTOR_ROOT / f"seed{seed}" / "training" / "actor_dose_manifest.json")
    joint_manifest = load_json(JOINT_ROOT / f"seed{seed}" / "training" / "joint_dose_manifest.json")
    holdout_validation = load_json(HOLDOUT_ROOT / f"seed{seed}" / "validation.json")
    assert holdout_validation["passed"] is True
    expected_hashes = {
        "actor_200k": actor_manifest["checkpoints"]["200000"]["sha256"],
        "joint_200k": joint_manifest["checkpoints"]["200000"]["sha256"],
    }
    original_actor = load_json(ACTOR_ROOT / f"seed{seed}" / "evaluation" / "actor_200k_policy.json")
    original_joint = load_json(JOINT_ROOT / f"seed{seed}" / "evaluation" / "joint_200k_policy.json")
    holdout_actor = load_json(HOLDOUT_ROOT / f"seed{seed}" / "actor_200k_policy.json")
    holdout_joint = load_json(HOLDOUT_ROOT / f"seed{seed}" / "joint_200k_policy.json")
    for model, data in (("actor_200k", original_actor), ("joint_200k", original_joint), ("actor_200k", holdout_actor), ("joint_200k", holdout_joint)):
        assert data["training_seed"] == seed
        assert data["checkpoint_sha256"] == expected_hashes[model]
    original = paired_contrast(original_actor, original_joint, 53000, 64000, 91000 + seed_index * 100)
    holdout = paired_contrast(holdout_actor, holdout_joint, 73000, 74000, 92000 + seed_index * 100)
    original_effect = original["return_mean_change"]
    holdout_effect = holdout["return_mean_change"]
    per_seed[str(seed)] = {
        "original": original,
        "holdout": holdout,
        "same_direction": bool(np.sign(original_effect) == np.sign(holdout_effect)),
        "holdout_minus_original_effect": holdout_effect - original_effect,
        "absolute_effect_magnitude_difference": abs(holdout_effect) - abs(original_effect),
    }

original_summary = cross_seed([per_seed[str(seed)]["original"]["return_mean_change"] for seed in SEEDS])
holdout_summary = cross_seed([per_seed[str(seed)]["holdout"]["return_mean_change"] for seed in SEEDS])
replication = {
    "same_direction_seed_count": sum(per_seed[str(seed)]["same_direction"] for seed in SEEDS),
    "original_and_holdout_mean_have_same_direction": bool(np.sign(original_summary["mean"]) == np.sign(holdout_summary["mean"])),
    "holdout_minus_original_per_seed": [per_seed[str(seed)]["holdout_minus_original_effect"] for seed in SEEDS],
    "note": "Same-direction descriptive replication is not statistical proof and does not add independent training seeds",
}

OUT.mkdir(parents=True, exist_ok=False)
result = {
    "scope": "Preregistered independent evaluation-seed replication of joint 200k minus actor 200k under K=1",
    "experimental_unit": "Independent training seed",
    "training_seeds": SEEDS,
    "new_policy_episodes": 900,
    "per_seed": per_seed,
    "original_cross_seed": original_summary,
    "holdout_cross_seed": holdout_summary,
    "replication": replication,
    "guardrails": protocol["guardrails"],
}
(OUT / "joint_dose_holdout_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

with (OUT / "joint_dose_holdout_contrasts.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["training_seed", "evaluation_set", "return_change", "return_eval_ci_low", "return_eval_ci_high", "early_termination_change", "early_eval_ci_low", "early_eval_ci_high", "same_direction_as_other_set"])
    for seed in SEEDS:
        for evaluation_set in ("original", "holdout"):
            row = per_seed[str(seed)][evaluation_set]
            writer.writerow([seed, evaluation_set, row["return_mean_change"], *row["return_change_evaluation_bootstrap_95pct_ci"], row["early_termination_rate_change"], *row["early_termination_change_evaluation_bootstrap_95pct_ci"], per_seed[str(seed)]["same_direction"]])

plt.style.use("seaborn-v0_8-whitegrid")
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(3)
width = 0.34
for offset, evaluation_set, color, label in ((-width / 2, "original", "#7E9FDF", "Original evaluation"), (width / 2, "holdout", "#A14E3C", "Independent holdout")):
    values = np.asarray([per_seed[str(seed)][evaluation_set]["return_mean_change"] for seed in SEEDS])
    intervals = [per_seed[str(seed)][evaluation_set]["return_change_evaluation_bootstrap_95pct_ci"] for seed in SEEDS]
    lows = np.asarray([interval[0] for interval in intervals])
    highs = np.asarray([interval[1] for interval in intervals])
    errors = np.vstack([values - lows, highs - values])
    bars = ax.bar(x + offset, values, width, yerr=errors, capsize=5, color=color, alpha=0.8, label=label)
    for bar, value in zip(bars, values):
        ax.annotate(f"{value:+.1f}", (bar.get_x() + bar.get_width() / 2, value), xytext=(0, 5 if value >= 0 else -15), textcoords="offset points", ha="center", fontsize=10, fontweight="bold")
ax.axhline(0, color="#333333", linestyle="--", linewidth=1)
ax.set_xticks(x, ["Seed 2", "Seed 3", "Seed 4"])
ax.set_ylabel("Mean K=1 return difference")
ax.set_title("Joint 200k minus actor 200k: original versus holdout", fontsize=16, fontweight="bold")
ax.legend()
ax.spines[["top", "right"]].set_visible(False)
fig.text(0.5, 0.015, "Error bars describe paired evaluation variability within each training seed, not cross-seed significance.", ha="center", fontsize=10, color="#4B5563")
fig.tight_layout(rect=[0, 0.05, 1, 1])
fig.savefig(OUT / "joint_dose_holdout_replication.png", dpi=180, bbox_inches="tight")
plt.close(fig)

lines = [
    "# Independent evaluation-seed holdout findings",
    "",
    "The holdout uses 100 new environment/policy seed pairs for each model and training seed (900 new K=1 episodes). Checkpoints and the primary endpoint are unchanged.",
    "",
    "| Training seed | Original joint−actor | Holdout joint−actor | Same direction | Holdout−original effect |",
    "|---|---:|---:|:---:|---:|",
]
for seed in SEEDS:
    row = per_seed[str(seed)]
    lines.append(f"| {seed} | {row['original']['return_mean_change']:+.2f} | {row['holdout']['return_mean_change']:+.2f} | {row['same_direction']} | {row['holdout_minus_original_effect']:+.2f} |")
lines.extend([
    "",
    f"Original three-seed mean: **{original_summary['mean']:+.2f}**, descriptive 95% interval [{original_summary['descriptive_student_t_95pct_ci_df2'][0]:+.2f}, {original_summary['descriptive_student_t_95pct_ci_df2'][1]:+.2f}].",
    "",
    f"Holdout three-seed mean: **{holdout_summary['mean']:+.2f}**, descriptive 95% interval [{holdout_summary['descriptive_student_t_95pct_ci_df2'][0]:+.2f}, {holdout_summary['descriptive_student_t_95pct_ci_df2'][1]:+.2f}].",
    "",
    f"Same-direction per-seed contrasts: **{replication['same_direction_seed_count']} / 3**. Original and holdout means have the same direction: **{replication['original_and_holdout_mean_have_same_direction']}**.",
    "",
    "Holdout evaluation seeds add robustness to evaluation sampling, but they do not add independent training runs. Three-seed intervals remain descriptive, and no unique causal mechanism or real-robot generalization is established.",
    "",
])
(OUT / "Joint_Dose_Holdout_Findings.md").write_text("\n".join(lines), encoding="utf-8")
print(json.dumps({"output": str(OUT), "original_mean": original_summary["mean"], "holdout_mean": holdout_summary["mean"], "same_direction_seed_count": replication["same_direction_seed_count"]}, indent=2))
