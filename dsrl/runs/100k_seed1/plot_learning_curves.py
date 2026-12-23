import json
from pathlib import Path

import matplotlib.pyplot as plt

RUN_DIR = Path(__file__).resolve().parent
with (RUN_DIR / "pilot_verification.json").open("r", encoding="utf-8") as f:
    report = json.load(f)

reward_series = report["scalar_series"]["SAC_1/rollout/ep_rew_mean"]
length_series = report["scalar_series"]["SAC_1/rollout/ep_len_mean"]
initial_raw_steps = report["raw_initial_collection_environment_steps"]
action_chunk_steps = report["action_chunk_steps"]


def coordinates(series):
    steps = [initial_raw_steps + action_chunk_steps * point["step"] for point in series]
    values = [point["value"] for point in series]
    return steps, values


reward_steps, rewards = coordinates(reward_series)
length_steps, block_lengths = coordinates(length_series)
lengths = [action_chunk_steps * value for value in block_lengths]

plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
fig.suptitle("DSRL on Walker2d-medium-v2 — seed 1", fontsize=17, fontweight="bold", y=0.98)

axes[0].plot(reward_steps, rewards, color="#2563EB", linewidth=1.8)
axes[0].set_ylabel("Training episode return")
axes[0].set_title("Rolling mean of completed training episodes (window ≤ 100)", fontsize=11)
axes[0].annotate(
    f"Last logged: {rewards[-1]:,.0f}",
    xy=(reward_steps[-1], rewards[-1]),
    xytext=(-105, -32),
    textcoords="offset points",
    arrowprops={"arrowstyle": "->", "color": "#2563EB"},
    color="#1E40AF",
    fontweight="bold",
)

axes[1].plot(length_steps, lengths, color="#059669", linewidth=1.8)
axes[1].set_ylabel("Raw simulator steps / episode")
axes[1].set_xlabel("Raw environment steps, including 32,016 initial collection steps")
axes[1].set_title("Training episode length (4 simulator steps per action-block call)", fontsize=11)
axes[1].annotate(
    f"Last logged: {lengths[-1]:,.0f}",
    xy=(length_steps[-1], lengths[-1]),
    xytext=(-105, 22),
    textcoords="offset points",
    arrowprops={"arrowstyle": "->", "color": "#059669"},
    color="#047857",
    fontweight="bold",
)

for axis in axes:
    axis.set_xlim(left=0, right=103000)
    axis.ticklabel_format(style="plain", axis="x")
    axis.spines[["top", "right"]].set_visible(False)

fig.text(
    0.5,
    0.012,
    "Training rollout diagnostics only — not fixed-seed policy evaluation.",
    ha="center",
    fontsize=10,
    color="#B45309",
)
fig.tight_layout(rect=[0, 0.045, 1, 0.95])
fig.savefig(RUN_DIR / "learning_curves.png", dpi=180, bbox_inches="tight")
plt.close(fig)

summary = {
    "algorithm": report["algorithm"],
    "environment": report["environment"],
    "seed": report["seed"],
    "verification_passed": report["passed"],
    "actual_summed_environment_transitions": report["actual_summed_environment_transitions"],
    "raw_training_environment_steps": report["raw_training_environment_steps"],
    "raw_initial_collection_environment_steps": initial_raw_steps,
    "raw_environment_steps_including_initial_collection": report["raw_environment_steps_including_initial_collection"],
    "config_to_final_save_elapsed_seconds": report["config_to_final_save_elapsed_seconds"],
    "training_reward_first_logged": rewards[0],
    "training_reward_last_logged": rewards[-1],
    "training_episode_length_raw_steps_first_logged": lengths[0],
    "training_episode_length_raw_steps_last_logged": lengths[-1],
    "evaluation_scope": "training rollout diagnostics; not fixed-seed evaluation",
}
with (RUN_DIR / "training_summary.json").open("w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
    f.write("\n")
print(json.dumps(summary, indent=2))
