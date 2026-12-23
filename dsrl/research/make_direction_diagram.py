from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent / "dppo_dsrl_comparison.png"
fig, ax = plt.subplots(figsize=(13, 7.2), dpi=180)
ax.set_xlim(0, 13)
ax.set_ylim(0, 7.2)
ax.axis("off")
fig.patch.set_facecolor("#F7F9FC")
ax.set_facecolor("#F7F9FC")

NAVY = "#183153"
BLUE = "#3478C9"
TEAL = "#16877A"
ORANGE = "#D57A2A"
GRAY = "#5D6B7A"
LIGHT_BLUE = "#E8F1FC"
LIGHT_TEAL = "#E5F5F1"
LIGHT_ORANGE = "#FCF0E3"
WHITE = "#FFFFFF"

def box(x, y, w, h, text, fc, ec, fontsize=12, weight="normal"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                       linewidth=1.6, edgecolor=ec, facecolor=fc)
    ax.add_patch(p)
    ax.text(x+w/2, y+h/2, text, ha="center", va="center", color=NAVY,
            fontsize=fontsize, weight=weight, linespacing=1.4)
    return p

def arrow(x1, y1, x2, y2, color=GRAY, style="-|>"):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=16,
                        linewidth=1.6, color=color, connectionstyle="arc3,rad=0")
    ax.add_patch(a)

ax.text(6.5, 6.75, "One Shared Starting Point, Two Independent Fine-Tuning Routes",
        ha="center", va="center", fontsize=18, weight="bold", color=NAVY)
ax.text(6.5, 6.34, "Same Walker2d checkpoint, observations, actions and reward; different trainable mechanisms",
        ha="center", va="center", fontsize=11, color=GRAY)

box(3.6, 5.15, 5.8, 0.78,
    "Shared pretrained Diffusion Policy\nofficial state_3000.pt",
    WHITE, BLUE, 13, "bold")

box(0.65, 3.45, 5.25, 1.15,
    "Yuxiang: DPPO\nUpdate diffusion-network weights\nPPO-style policy gradients",
    LIGHT_BLUE, BLUE, 13, "bold")
box(7.1, 3.45, 5.25, 1.15,
    "Your independent study: DSRL\nFreeze diffusion-network weights\nTrain a latent-noise controller",
    LIGHT_TEAL, TEAL, 13, "bold")
arrow(5.25, 5.15, 3.3, 4.60, BLUE)
arrow(7.75, 5.15, 9.7, 4.60, TEAL)

box(0.65, 2.03, 5.25, 0.72,
    "20 denoising steps; 10 fine-tuned",
    WHITE, BLUE, 11)
box(7.1, 2.03, 5.25, 0.72,
    "5-step DDIM; black-box forward passes",
    WHITE, TEAL, 11)
arrow(3.275, 3.45, 3.275, 2.75, BLUE)
arrow(9.725, 3.45, 9.725, 2.75, TEAL)

box(3.6, 0.62, 5.8, 0.78,
    "Common controlled evaluation\nreturn • displacement • survival • robustness • cost",
    LIGHT_ORANGE, ORANGE, 12, "bold")
arrow(3.275, 2.03, 5.25, 1.40, ORANGE)
arrow(9.725, 2.03, 7.75, 1.40, ORANGE)

ax.text(6.5, 0.20,
        "Fair comparison: raw environment steps, matched evaluation seeds, and identical test conditions",
        ha="center", va="center", fontsize=11, color=GRAY)

plt.tight_layout(pad=0.6)
fig.savefig(OUT, bbox_inches="tight", facecolor=fig.get_facecolor())
print(f"created={OUT}")
print(f"size_bytes={OUT.stat().st_size}")
