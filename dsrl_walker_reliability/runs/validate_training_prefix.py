"""Audit configuration matching and prefix reproducibility for the seed-1 dose control."""
import json
import math
import re
from pathlib import Path

import yaml
import matplotlib.pyplot as plt

RUNS = Path(__file__).resolve().parent
OLD_DIR = RUNS / "100k_seed1"
NEW_DIR = RUNS / "400k_seed1"
OLD_LOG = OLD_DIR / "training_stdout.log"
NEW_LOG = NEW_DIR / "training_stdout_snapshot.log"
OUTPUT = NEW_DIR / "training_prefix_validation.json"
KEYS = [
    "total_timesteps",
    "ep_rew_mean",
    "ep_len_mean",
    "actor_loss",
    "critic_loss",
    "noise_critic_loss",
    "ent_coef",
]
VALUE_RE = re.compile(r"^\|\s*([a-z_]+)\s*\|\s*([^|]+?)\s*\|\s*$")
ALLOWED_CONFIG_CHANGES = {
    "name",
    "logdir",
    "log_dir",
    "save_model_interval",
    "train.total_timesteps",
}


def parse(path):
    blocks = re.split(r"^-{5,}\s*$", path.read_text(encoding="utf-8"), flags=re.MULTILINE)
    rows = []
    for block in blocks:
        values = {}
        for line in block.splitlines():
            match = VALUE_RE.match(line)
            if not match:
                continue
            key, raw = match.groups()
            try:
                values[key] = float(raw)
            except ValueError:
                pass
        if "total_timesteps" in values and "actor_loss" in values:
            values["total_timesteps"] = int(values["total_timesteps"])
            rows.append(values)
    result = {}
    for row in rows:
        update = int(row["n_updates"])
        assert update not in result, f"Duplicate gradient-update count: {update}"
        result[update] = row
    return result


def flatten_config(value, prefix=""):
    result = {}
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            result.update(flatten_config(child, path))
    else:
        result[prefix] = value
    return result


old_config = flatten_config(yaml.safe_load((OLD_DIR / "config.yaml").read_text(encoding="utf-8")))
new_config = flatten_config(yaml.safe_load((NEW_DIR / "config_snapshot.yaml").read_text(encoding="utf-8")))
config_differences = {
    key: {"100k": old_config.get(key), "400k": new_config.get(key)}
    for key in sorted(set(old_config) | set(new_config))
    if old_config.get(key) != new_config.get(key)
}
unexpected_config_changes = sorted(set(config_differences) - ALLOWED_CONFIG_CHANGES)
assert not unexpected_config_changes, f"Unexpected configuration differences: {unexpected_config_changes}"

old = parse(OLD_LOG)
new = parse(NEW_LOG)
common = sorted(set(old) & set(new))
assert common, "No common gradient-update counts found"
comparisons = {}
for key in KEYS:
    pairs = [(update, old[update][key], new[update][key]) for update in common if key in old[update] and key in new[update]]
    assert pairs, key
    differences = [new_value - old_value for _, old_value, new_value in pairs]
    comparisons[key] = {
        "matched_log_points": len(pairs),
        "first_matched_gradient_update": pairs[0][0],
        "last_matched_gradient_update": pairs[-1][0],
        "max_absolute_difference": max(map(abs, differences)),
        "all_exactly_equal": all(old_value == new_value for _, old_value, new_value in pairs),
        "all_close_1e-12": all(math.isclose(old_value, new_value, rel_tol=1e-12, abs_tol=1e-12) for _, old_value, new_value in pairs),
    }

prefix_exact = all(item["all_close_1e-12"] for item in comparisons.values())
report = {
    "scope": "Configuration and prefix-reproducibility audit for the seed-1 100k versus 400k training-dose control",
    "original_log": str(OLD_LOG),
    "extended_log_snapshot": str(NEW_LOG),
    "original_logged_training_points": len(old),
    "extended_logged_training_points_in_snapshot": len(new),
    "common_gradient_update_counts": len(common),
    "common_gradient_update_range": [min(common), max(common)],
    "covers_original_logged_prefix": max(new) >= 41800,
    "config_differences": config_differences,
    "unexpected_config_changes": unexpected_config_changes,
    "comparisons": comparisons,
    "prefix_exactly_reproduced": prefix_exact,
    "interpretation": (
        "Logged optimization metrics match across the overlapping prefix; wall-clock FPS and elapsed time are excluded."
        if prefix_exact
        else "The training prefix is not bit-exact despite matched optimization settings and seed. Treat this as a matched-configuration dose comparison, not a deterministic continuation; one training seed remains a limitation."
    ),
}
OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
fig.suptitle("Seed-1 training-dose control: optimization traces", fontsize=17, fontweight="bold")
panels = [
    ("ep_rew_mean", "A. Training episode return", "Recent mean return"),
    ("actor_loss", "B. Noise-actor loss", "Loss (descriptive)"),
    ("critic_loss", "C. Action-critic loss", "Loss (descriptive)"),
    ("noise_critic_loss", "D. Noise-critic loss", "Loss (descriptive)"),
]
for ax, (key, title, ylabel) in zip(axes.flat, panels):
    for rows, label, color in [(old, "100k run", "#6B7280"), (new, "400k run", "#2563EB")]:
        ordered = [rows[update] for update in sorted(rows)]
        ax.plot([row["total_timesteps"] for row in ordered], [row[key] for row in ordered], label=label, color=color, alpha=0.8, linewidth=1.4)
    ax.axvline(17000, color="#111827", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Online action-block steps")
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="best", fontsize=9)
fig.text(0.5, 0.01, "Same seed and matched optimization settings; non-bit-exact GPU/parallel execution is a limitation. Loss magnitudes are diagnostics, not accuracy scores.", ha="center", fontsize=9, color="#4B5563")
fig.tight_layout(rect=[0, 0.04, 1, 0.95])
fig.savefig(NEW_DIR / "training_prefix_comparison.png", dpi=180, bbox_inches="tight")
plt.close(fig)
print(json.dumps(report, indent=2))
