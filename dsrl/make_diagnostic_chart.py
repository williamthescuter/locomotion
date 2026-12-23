from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

root = Path(r"<workspace>")
data = json.loads((root / "dsrl_walker_reliability/runs/actor_dose_diagnostic/analysis/actor_dose_diagnostic_analysis.json").read_text())
out = root / "working files/decks/dsrl_english_6min-543c7ca3/media/diagnostic_results.png"
out.parent.mkdir(parents=True, exist_ok=True)

models = ["source_0", "actor_50k", "actor_200k"]
labels = ["Source", "Actor 50k", "Actor 200k"]
seed_colors = ["#E3AC62", "#7E9FDF", "#62BBA4"]
seed_values = np.array([
    data["aggregate_metrics"][m]["mean_spearman_per_state"]["values_seed_2_3_4"]
    for m in models
])
mean_values = seed_values.mean(axis=1)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), facecolor="white")
plt.rcParams.update({"font.family": "Arial", "font.size": 11})

ax = axes[0]
x = np.arange(3)
ax.axhline(0, color="#777777", linewidth=1, linestyle="--", zorder=1)
ax.plot(x, mean_values, color="#202725", linewidth=2.2, marker="o", markersize=7, label="Mean of seed means", zorder=3)
for seed_idx, color in enumerate(seed_colors):
    ax.scatter(x + (seed_idx - 1) * 0.055, seed_values[:, seed_idx], s=42, color=color,
               edgecolor="white", linewidth=0.7, label=f"Seed {seed_idx + 2}", zorder=4)
for xi, value in zip(x, mean_values):
    ax.annotate(f"{value:+.3f}", (xi, value), xytext=(0, 11), textcoords="offset points",
                ha="center", fontsize=11, fontweight="bold", color="#202725")
ax.set_title("A. Critic ranking versus actor dose", loc="left", fontsize=14, fontweight="bold")
ax.set_ylabel("Mean Spearman correlation within each state")
ax.set_xticks(x, labels)
ax.set_ylim(-0.23, 0.48)
ax.grid(axis="y", color="#E4E4E4", linewidth=0.8)
ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=9)

ax = axes[1]
drift = data["paired_action_drift"]
comparisons = ["actor_50k_minus_source_0", "actor_200k_minus_source_0"]
drift_values = np.array([[drift[c][str(s)]["paired_action_rms_drift_mean"] for s in (2, 3, 4)] for c in comparisons])
drift_means = drift_values.mean(axis=1)
x = np.arange(2)
bars = ax.bar(x, drift_means, width=0.55, color=["#8DA7D8", "#A14E3C"], alpha=0.88, zorder=2)
for seed_idx, color in enumerate(seed_colors):
    ax.scatter(x + (seed_idx - 1) * 0.09, drift_values[:, seed_idx], s=46, color=color,
               edgecolor="white", linewidth=0.7, zorder=4)
for bar, value in zip(bars, drift_means):
    ax.annotate(f"{value:.4f}", (bar.get_x() + bar.get_width() / 2, value), xytext=(0, 8),
                textcoords="offset points", ha="center", fontsize=12, fontweight="bold")
ax.set_title("B. Paired action drift from source", loc="left", fontsize=14, fontweight="bold")
ax.set_ylabel("RMS drift across action dimensions")
ax.set_xticks(x, ["Actor 50k", "Actor 200k"])
ax.set_ylim(0, 0.32)
ax.grid(axis="y", color="#E4E4E4", linewidth=0.8)

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#AAAAAA")
    ax.set_axisbelow(True)

fig.text(0.5, 0.015, "Dots show training seeds 2, 3 and 4. Summary bars and lines use the mean of the three seed means.",
         ha="center", fontsize=10, color="#68706B")
fig.tight_layout(rect=(0, 0.055, 1, 1), w_pad=3.5)
fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
print(f"{out} ({out.stat().st_size / 1024:.1f} KiB)")
