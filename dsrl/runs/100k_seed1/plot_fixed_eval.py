import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUN_DIR = Path(__file__).resolve().parent
with (RUN_DIR / "fixed_eval_20.json").open("r", encoding="utf-8") as f:
    report = json.load(f)

rows = report["episodes_data"]
summary = report["summary"]
episodes = np.array([row["episode_index"] + 1 for row in rows])
returns = np.array([row["return"] for row in rows])
lengths = np.array([row["raw_steps"] for row in rows])
full = lengths >= report["max_episode_raw_steps"]
colors = np.where(full, "#059669", "#D97706")

plt.style.use("seaborn-v0_8-whitegrid")
fig, ax = plt.subplots(figsize=(12, 6.5))
ax.bar(episodes, returns, color=colors, width=0.76, alpha=0.9)
mean = summary["return_mean"]
ci = summary["return_mean_95ci_half_width_student_t"]
median = summary["return_median"]
ax.axhline(mean, color="#2563EB", linewidth=2, label=f"Mean: {mean:,.0f}")
ax.axhspan(mean - ci, mean + ci, color="#2563EB", alpha=0.10, label=f"95% CI: ±{ci:,.0f}")
ax.axhline(median, color="#7C3AED", linewidth=1.6, linestyle="--", label=f"Median: {median:,.0f}")

for x, value, is_full in zip(episodes, returns, full):
    if not is_full:
        ax.text(x, value + 75, f"{value:,.0f}", ha="center", va="bottom", fontsize=8, color="#92400E")

ax.set_title("DSRL Walker2d — fixed-seed closed-loop evaluation", fontsize=17, fontweight="bold", pad=16)
ax.text(
    0.5,
    1.01,
    "Seed 1 final checkpoint · 20 episodes · stochastic actor + deterministic DDIM",
    transform=ax.transAxes,
    ha="center",
    fontsize=10.5,
    color="#4B5563",
)
ax.set_xlabel("Evaluation episode (fixed environment and policy seeds)")
ax.set_ylabel("Undiscounted episode return")
ax.set_xticks(episodes)
ax.set_ylim(0, max(4400, returns.max() * 1.15))
metric_legend = ax.legend(loc="lower right", frameon=True)
ax.add_artist(metric_legend)
ax.spines[["top", "right"]].set_visible(False)

from matplotlib.patches import Patch
legend_handles = [
    Patch(facecolor="#059669", label=f"Reached 1,000 raw steps ({int(full.sum())}/20)"),
    Patch(facecolor="#D97706", label=f"Ended before 1,000 raw steps ({int((~full).sum())}/20)"),
]
ax.add_artist(ax.legend(handles=legend_handles, loc="upper left", frameon=True))

fig.text(
    0.5,
    0.015,
    f"Mean episode length: {summary['raw_length_mean']:.1f} raw steps · "
    f"Minimum return: {summary['return_min']:,.0f} · Evaluation time: {report['elapsed_seconds']:.1f} s",
    ha="center",
    fontsize=10,
    color="#4B5563",
)
fig.tight_layout(rect=[0, 0.045, 1, 1])
fig.savefig(RUN_DIR / "fixed_eval_returns.png", dpi=180, bbox_inches="tight")
plt.close(fig)
print(RUN_DIR / "fixed_eval_returns.png")
