"""Rebuild the three figures from measurements. No simulator or network needed."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from reproduce import audit_sampling, load
from stage_data import ARMS, DATA, ROOT, mean_batches, trace_actions

OUT = ROOT / "assets/figures"
INK = "#122f38"
MUTE = "#496574"
TEAL = "#04786e"
RED = "#b84a31"
BLUE = "#315bb4"
GRID = "#dfe8e7"
COLORS = [TEAL, RED, BLUE]
LABELS = ["Uniform", "48 / 48 / 32", "72 / 36 / 20"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.edgecolor": GRID,
        "text.color": INK,
        "axes.labelcolor": MUTE,
        "xtick.color": MUTE,
        "ytick.color": MUTE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
        "axes.grid": False,
        "legend.frameon": False,
    }
)


def canvas(tag, title, caption, height=5.5):
    fig = plt.figure(figsize=(12, height), facecolor="white")
    fig.text(0.05, 1 - 0.38 / height, tag, weight="bold", fontsize=10, color=TEAL)
    fig.text(0.05, 1 - 0.84 / height, title, fontsize=20, weight="bold")
    fig.text(0.05, 0.21 / height, caption, fontsize=10, color=MUTE)
    return fig


def save(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=160)
    plt.close(fig)


def transfers():
    d = load("confirm")
    sample = audit_sampling()
    fig = canvas(
        "03    /    HUMANOID     •     REPLAY SAMPLING",
        "More late-stage samples did not raise the six-transfer rate",
        "Each policy group covers 3 training seeds × 200 shared starts. The two quota schedules use 128 samples per update.",
    )
    a = fig.add_axes([0.065, 0.225, 0.27, 0.49])
    b = fig.add_axes([0.45, 0.225, 0.495, 0.49])
    a.set_title(
        "Late-stage share of each batch", loc="left", pad=14, fontsize=12, weight="bold"
    )
    bar = a.bar(range(3), [sample[k] for k in ARMS], color=COLORS, width=0.56)
    a.bar_label(
        bar,
        labels=[f"{x.get_height():.3f}%".replace(".000%", "%") for x in bar],
        padding=5,
        fontsize=11,
        weight="bold",
    )
    a.set(ylim=(0, 32), yticks=[], xticks=range(3))
    a.set_xticklabels(["Uniform", "48 / 48 / 32", "72 / 36 / 20"], fontsize=10)
    b.set_title(
        "Episodes reaching each transfer count",
        loc="left",
        pad=14,
        fontsize=12,
        weight="bold",
    )
    k = np.arange(1, 9)
    for j, arm in enumerate(ARMS):
        rates = [100 * np.mean(d[arm][..., 4] >= t) for t in k]
        b.plot(
            k,
            rates,
            label=LABELS[j],
            color=COLORS[j],
            marker=["o", "s", "^"][j],
            ms=6,
            lw=2.3,
            ls=["-", "--", "-."][j],
        )
    b.axvline(6, color=MUTE, lw=0.9, ls=":", zorder=0)
    b.set(
        xlim=(0.8, 8.25),
        xticks=k,
        ylim=(-2, 105),
        yticks=[0, 25, 50, 75, 100],
        xlabel="Minimum number of transfers",
    )
    b.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    b.grid(axis="y", color=GRID)
    b.legend(loc="lower left", fontsize=10)
    b.annotate(
        "42.7% tie",
        xy=(6, 42.67),
        xytext=(6.35, 61),
        fontsize=11,
        fontweight="bold",
        arrowprops={"arrowstyle": "-", "color": MUTE},
    )
    save(fig, "replay-results")


def feet():
    a = np.loadtxt(DATA / "traces/mild_max.csv", delimiter=",", skiprows=1)
    times = a[:, 0]
    switches = np.where(np.diff(a[:, 7], prepend=0) > 0)[0]
    fig = canvas(
        "02    /    HUMANOID     •     TRAINING SEED 104     /     RESET 211073",
        "Twelve transfers, then loss of balance at 5.67 seconds",
        "Dots mark counted transfers. The robot moved 4.257 m, but the episode ended well before the 15 s limit.",
    )
    ax = fig.add_axes([0.105, 0.218, 0.835, 0.51])
    for ix, color, label in [(1, TEAL, "Left foot"), (2, RED, "Right foot")]:
        ax.plot(times, a[:, ix], lw=1.5, label=label, color=color)
    ax.grid(axis="y", color=GRID)
    ax.set_xlim(0, 5.8)
    ax.set_xlabel("Simulation time (s)")
    ax.set_ylabel("Vertical load (N)", labelpad=12)
    ax.set_ylim(0, a[:, 1:3].max() * 1.17)
    ymax = ax.get_ylim()[1]
    for i in switches:
        ax.vlines(times[i], 0, 0.93 * ymax, color="#aab8bd", lw=0.8, ls=":", zorder=0)
    ax.scatter(
        times[switches],
        np.repeat(ymax * 0.94, len(switches)),
        s=34,
        color=INK,
        zorder=5,
    )
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(-0.02, 1.02))
    save(fig, "foot-load")


def stages():
    batches = mean_batches()
    actions = trace_actions()
    sequence = np.array([row["stage"] for row in actions])
    tones = [TEAL, "#4263a2", "#b04625"]
    fig = canvas(
        "01    /    DDPG     •     STAGE-STRATIFIED REPLAY",
        "How a transfer changes the next training example",
        "Uniform counts are averages over 82,500 batches. Each fixed schedule draws 128 examples per update.",
        height=6.4,
    )
    fig.text(0.05, 0.774, "One recorded episode", fontsize=12, weight="bold")
    fig.text(
        0.31,
        0.774,
        "The action completing transfer six is still in the middle group.",
        fontsize=11,
        color=MUTE,
    )
    ax = fig.add_axes([0.05, 0.62, 0.90, 0.10])
    ax.set_axis_off()
    ax.set_xlim(0, len(actions))
    offset = 0
    for k, label in enumerate(["0–3 transfers", "4–5", "6+ transfers"]):
        n = int((sequence == k).sum())
        ax.barh(0, n, left=offset, height=1, color=tones[k], edgecolor="white")
        ax.text(
            offset + n / 2,
            0,
            label,
            ha="center",
            va="center",
            fontsize=11,
            color="white",
            weight="bold",
        )
        first, last = offset + 1, offset + n
        offset += n
        ax.text(
            first - 1 + n / 2,
            -0.86,
            f"Actions {first}–{last}",
            ha="center",
            va="center",
            color=MUTE,
            fontsize=10,
        )
    ax.set_ylim(-0.5, 0.5)
    fig.text(0.05, 0.45, "Training samples per batch", fontsize=12, weight="bold")
    fig.text(
        0.345,
        0.45,
        "Early, middle and late experience across three training seeds",
        color=MUTE,
        fontsize=11,
    )
    ax = fig.add_axes([0.205, 0.105, 0.74, 0.286])
    ax.set_axis_off()
    ax.set(xlim=(0, 128), ylim=(-0.5, 2.5))
    for i, arm in enumerate(ARMS):
        y = 2 - i
        ax.text(-26.8, y, LABELS[i], ha="left", va="center", weight="bold")
        offset = 0
        for k, n in enumerate(batches[arm]):
            ax.barh(y, n, left=offset, height=0.76, color=tones[k], edgecolor="white")
            ax.text(
                offset + n / 2,
                y,
                f"{n:.2f}" if arm == "uniform" else f"{n:.0f}",
                ha="center",
                va="center",
                color="white",
                weight="bold",
            )
            offset += n
    save(fig, "stage-sampling")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    stages()
    feet()
    transfers()
