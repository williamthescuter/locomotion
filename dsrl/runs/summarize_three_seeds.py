import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUNS_DIR = Path(__file__).resolve().parent
SEEDS = [1, 2, 3]
EXPECTED_RAW_STEPS = 100016
EXPECTED_TEST_SEEDS = [(10000 + i, 20000 + i) for i in range(20)]

models = []
for seed in SEEDS:
    run_dir = RUNS_DIR / f"100k_seed{seed}"
    with (run_dir / "pilot_verification.json").open("r", encoding="utf-8") as f:
        verification = json.load(f)
    with (run_dir / "fixed_eval_20.json").open("r", encoding="utf-8") as f:
        evaluation = json.load(f)

    assert verification["passed"] is True
    assert verification["seed"] == seed
    assert evaluation["training_seed"] == seed
    assert verification["raw_environment_steps_including_initial_collection"] == EXPECTED_RAW_STEPS
    assert verification["actual_summed_environment_transitions"] == 17000
    assert evaluation["episodes_completed"] == 20
    assert evaluation["checkpoint_sha256"] == verification["checkpoints"][0]["sha256"]
    assert verification["checkpoints"][0]["zip_corrupt_member"] is None
    test_seeds = [(row["env_seed"], row["policy_seed"]) for row in evaluation["episodes_data"]]
    assert test_seeds == EXPECTED_TEST_SEEDS

    rewards = verification["scalar_series"]["SAC_1/rollout/ep_rew_mean"]
    returns = np.array([row["return"] for row in evaluation["episodes_data"]], dtype=np.float64)
    lengths = np.array([row["raw_steps"] for row in evaluation["episodes_data"]], dtype=np.int64)
    models.append({
        "seed": seed,
        "verification": verification,
        "evaluation": evaluation,
        "returns": returns,
        "lengths": lengths,
        "reward_series": rewards,
    })

seed_records = []
for model in models:
    returns = model["returns"]
    lengths = model["lengths"]
    summary = model["evaluation"]["summary"]
    seed_records.append({
        "training_seed": model["seed"],
        "raw_environment_steps": EXPECTED_RAW_STEPS,
        "training_seconds_config_to_final_save": model["verification"]["config_to_final_save_elapsed_seconds"],
        "training_reward_first_logged": model["reward_series"][0]["value"],
        "training_reward_last_logged": model["reward_series"][-1]["value"],
        "evaluation_episodes": len(returns),
        "evaluation_return_mean": float(returns.mean()),
        "evaluation_return_std_sample": float(returns.std(ddof=1)),
        "evaluation_return_median": float(np.median(returns)),
        "evaluation_return_min": float(returns.min()),
        "evaluation_return_max": float(returns.max()),
        "evaluation_mean_95ci_half_width_student_t": summary["return_mean_95ci_half_width_student_t"],
        "evaluation_raw_length_mean": float(lengths.mean()),
        "full_length_episodes": int((lengths == 1000).sum()),
        "full_length_episode_rate": float((lengths == 1000).mean()),
        "checkpoint_sha256": model["evaluation"]["checkpoint_sha256"],
    })

seed_means = np.array([row["evaluation_return_mean"] for row in seed_records])
all_returns = np.concatenate([model["returns"] for model in models])
all_lengths = np.concatenate([model["lengths"] for model in models])
paired_episode_means = np.mean(np.stack([model["returns"] for model in models]), axis=0)

report = {
    "scope": "Three independent DSRL-NA training seeds with identical fixed-seed closed-loop evaluation; not a DPPO/DDPG comparison",
    "environment": "walker2d-medium-v2",
    "training_seeds": SEEDS,
    "raw_environment_steps_per_seed": EXPECTED_RAW_STEPS,
    "evaluation_episodes_per_seed": 20,
    "total_evaluation_episodes": len(all_returns),
    "fixed_environment_and_policy_seed_pairs": EXPECTED_TEST_SEEDS,
    "validation": {
        "all_training_verifications_passed": True,
        "all_checkpoint_hashes_match_evaluation": True,
        "all_evaluation_episode_counts_complete": True,
        "identical_fixed_test_seeds_across_models": True,
    },
    "per_seed": seed_records,
    "across_seed_summary": {
        "mean_of_seed_mean_returns": float(seed_means.mean()),
        "sample_std_of_seed_mean_returns": float(seed_means.std(ddof=1)),
        "min_seed_mean_return": float(seed_means.min()),
        "max_seed_mean_return": float(seed_means.max()),
        "pooled_60_episode_return_mean_descriptive": float(all_returns.mean()),
        "pooled_60_episode_return_std_sample_descriptive": float(all_returns.std(ddof=1)),
        "pooled_60_episode_return_median_descriptive": float(np.median(all_returns)),
        "pooled_60_episode_return_min": float(all_returns.min()),
        "pooled_60_episode_return_max": float(all_returns.max()),
        "pooled_full_length_episode_rate": float((all_lengths == 1000).mean()),
        "pooled_raw_length_mean": float(all_lengths.mean()),
        "total_training_seconds_config_to_final_save": float(sum(row["training_seconds_config_to_final_save"] for row in seed_records)),
    },
    "paired_episode_mean_returns": [float(value) for value in paired_episode_means],
    "interpretation_limit": "Three seeds quantify limited training variability; same-budget DPPO/DDPG results are not included, so no relative algorithmic superiority is established.",
}

output_json = RUNS_DIR / "three_seed_summary.json"
output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

with (RUNS_DIR / "three_seed_episode_returns.csv").open("w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["training_seed", "evaluation_episode", "env_seed", "policy_seed", "return", "raw_steps", "reached_1000_steps"])
    for model in models:
        for row in model["evaluation"]["episodes_data"]:
            writer.writerow([
                model["seed"],
                row["episode_index"] + 1,
                row["env_seed"],
                row["policy_seed"],
                row["return"],
                row["raw_steps"],
                row["reached_max_episode_steps"],
            ])

plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw={"width_ratios": [1.25, 1]})
fig.suptitle("DSRL Walker2d — three-seed reliability check", fontsize=18, fontweight="bold", y=0.98)
colors = {1: "#2563EB", 2: "#D97706", 3: "#059669"}

ax = axes[0]
for model in models:
    seed = model["seed"]
    series = model["reward_series"]
    x = [32016 + 4 * point["step"] for point in series]
    y = [point["value"] for point in series]
    ax.plot(x, y, linewidth=1.6, alpha=0.9, color=colors[seed], label=f"Training seed {seed}")
ax.set_title("A. Training rollout diagnostics", fontsize=13, fontweight="bold")
ax.set_xlabel("Raw environment steps, including initial collection")
ax.set_ylabel("Rolling mean training episode return")
ax.legend(loc="lower right")
ax.spines[["top", "right"]].set_visible(False)

ax = axes[1]
returns_by_seed = [model["returns"] for model in models]
box = ax.boxplot(
    returns_by_seed,
    positions=[1, 2, 3],
    widths=0.48,
    patch_artist=True,
    showfliers=False,
    medianprops={"color": "#111827", "linewidth": 1.5},
    whiskerprops={"color": "#6B7280"},
    capprops={"color": "#6B7280"},
)
for patch, seed in zip(box["boxes"], SEEDS):
    patch.set_facecolor(colors[seed])
    patch.set_alpha(0.18)
    patch.set_edgecolor(colors[seed])

rng = np.random.default_rng(7)
for position, model in zip([1, 2, 3], models):
    seed = model["seed"]
    values = model["returns"]
    jitter = rng.uniform(-0.12, 0.12, size=len(values))
    ax.scatter(position + jitter, values, s=32, color=colors[seed], alpha=0.78, edgecolor="white", linewidth=0.4, zorder=3)
    mean = values.mean()
    ax.scatter(position, mean, marker="D", s=90, color=colors[seed], edgecolor="white", linewidth=1.0, zorder=5)
    ax.annotate(f"Mean {mean:,.0f}", (position, mean), xytext=(0, 14), textcoords="offset points", ha="center", fontweight="bold", color=colors[seed])

pooled_mean = all_returns.mean()
ax.axhline(pooled_mean, color="#4B5563", linestyle="--", linewidth=1.3, label=f"Pooled mean: {pooled_mean:,.0f}")
ax.set_title("B. Same 20 fixed tests per final model", fontsize=13, fontweight="bold")
ax.set_xlabel("Training seed")
ax.set_ylabel("Fixed-test episode return")
ax.set_xticks([1, 2, 3], [f"Seed {seed}" for seed in SEEDS])
ax.set_ylim(0, max(4500, all_returns.max() * 1.17))
ax.legend(loc="lower right")
ax.spines[["top", "right"]].set_visible(False)

fig.text(
    0.5,
    0.02,
    f"Each model: 100,016 raw training steps · 60 evaluation episodes total · "
    f"Full-length rate: {(all_lengths == 1000).mean():.0%} · No DPPO/DDPG comparison implied",
    ha="center",
    fontsize=10,
    color="#4B5563",
)
fig.tight_layout(rect=[0, 0.055, 1, 0.93])
fig.savefig(RUNS_DIR / "three_seed_summary.png", dpi=180, bbox_inches="tight")
plt.close(fig)

print(json.dumps({"per_seed": seed_records, "across_seed_summary": report["across_seed_summary"]}, indent=2))
print(output_json)
