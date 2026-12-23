"""Analyze the preregistered development-seed online continuation pilot."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUNS = Path(__file__).resolve().parent
ROOT = RUNS / "online_continuation_pilot"
OUT = ROOT / "analysis"
MODELS = ["source_0", "actor_200k_fixed", "joint_200k_fixed", "online_40k", "online_80k"]
N_BOOTSTRAP = 10000

protocol = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
assert protocol["status"] == "fixed_before_online_training"
assert protocol["development_training_seed"] == 2
assert protocol["online_training"]["new_sb3_transitions"] == 80000
assert protocol["pilot_evaluation"]["full_episodes"] == 500
validation = json.loads((ROOT / "seed2/validation.json").read_text(encoding="utf-8"))
assert validation["passed"] is True
assert validation["total_evaluation_episodes"] == 500


def load_policy(model):
    data = json.loads((ROOT / f"seed2/evaluation/{model}_policy.json").read_text(encoding="utf-8"))
    rows = data["method_results"]["stochastic_k1"]["episodes_data"]
    assert len(rows) == 100
    assert [(row["env_seed"], row["policy_seed"]) for row in rows] == [
        (83000 + index, 84000 + index) for index in range(100)
    ]
    return data, rows


def bootstrap(values, seed):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(N_BOOTSTRAP, len(values)))
    means = values[indices].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def summary(rows):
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


def contrast(left, right, seed):
    return_delta = np.asarray([b["return"] - a["return"] for a, b in zip(left, right)], dtype=np.float64)
    early_delta = np.asarray(
        [(b["raw_steps"] < 1000) - (a["raw_steps"] < 1000) for a, b in zip(left, right)],
        dtype=np.float64,
    )
    return {
        "return_mean_change": float(return_delta.mean()),
        "return_change_evaluation_bootstrap_95pct_ci": bootstrap(return_delta, seed),
        "early_termination_rate_change": float(early_delta.mean()),
        "early_termination_change_evaluation_bootstrap_95pct_ci": bootstrap(early_delta, seed + 1),
        "return_improved_episodes": int((return_delta > 1e-4).sum()),
        "return_worsened_episodes": int((return_delta < -1e-4).sum()),
    }


policies = {}
metrics = {}
for model in MODELS:
    data, rows = load_policy(model)
    policies[model] = rows
    metrics[model] = summary(rows)

specs = {
    "primary_online80k_minus_source": ("source_0", "online_80k"),
    "online80k_minus_joint200k_fixed": ("joint_200k_fixed", "online_80k"),
    "online80k_minus_actor200k_fixed": ("actor_200k_fixed", "online_80k"),
    "online40k_minus_source": ("source_0", "online_40k"),
    "online80k_minus_online40k": ("online_40k", "online_80k"),
}
contrasts = {
    name: contrast(policies[left], policies[right], 101000 + index * 100)
    for index, (name, (left, right)) in enumerate(specs.items())
}
primary = contrasts["primary_online80k_minus_source"]
gate = {
    "mean_return_positive": primary["return_mean_change"] > 0,
    "early_termination_change_at_most_0.05": primary["early_termination_rate_change"] <= 0.05,
}
gate["expand_to_confirmation"] = all(gate.values())

OUT.mkdir(parents=True, exist_ok=False)
result = {
    "scope": "Single-development-seed online DSRL continuation pilot; not independent confirmation",
    "training_seed": 2,
    "new_environment_transitions": validation["new_environment_transitions"],
    "actor_updates_added": validation["actor_updates_added"],
    "noise_critic_updates_added": validation["noise_critic_updates_added"],
    "evaluation_episodes": 500,
    "policy_metrics": metrics,
    "contrasts": contrasts,
    "confirmation_gate": gate,
    "guardrails": protocol["guardrails"],
}
(OUT / "online_continuation_pilot_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

with (OUT / "online_continuation_pilot_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["model", "return_mean", "return_median", "early_termination_rate", "worst_20pct_return_mean"])
    for model in MODELS:
        row = metrics[model]
        writer.writerow([model, row["return_mean"], row["return_median"], row["early_termination_rate"], row["worst_20pct_return_mean"]])
with (OUT / "online_continuation_pilot_contrasts.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["contrast", "return_change", "return_ci_low", "return_ci_high", "early_change", "early_ci_low", "early_ci_high"])
    for name, row in contrasts.items():
        writer.writerow([name, row["return_mean_change"], *row["return_change_evaluation_bootstrap_95pct_ci"], row["early_termination_rate_change"], *row["early_termination_change_evaluation_bootstrap_95pct_ci"]])

plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
labels = ["Source", "Actor\nfixed 200k", "Joint\nfixed 200k", "Online\n40k", "Online\n80k"]
colors = ["#4B5563", "#7E9FDF", "#A14E3C", "#62BBA4", "#187B67"]
returns = [metrics[model]["return_mean"] for model in MODELS]
early = [100 * metrics[model]["early_termination_rate"] for model in MODELS]
for ax, values, title, ylabel in (
    (axes[0], returns, "A. K=1 mean return", "Mean return"),
    (axes[1], early, "B. Early termination", "Early termination (%)"),
):
    bars = ax.bar(np.arange(len(MODELS)), values, color=colors, alpha=0.85, width=0.68)
    ax.set_xticks(np.arange(len(MODELS)), labels)
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    for bar, value in zip(bars, values):
        ax.annotate(f"{value:.1f}", (bar.get_x() + bar.get_width() / 2, value), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=9, fontweight="bold")
fig.suptitle("Fresh-data online continuation: development seed 2", fontsize=17, fontweight="bold")
fig.text(0.5, 0.01, "Same 100 environment/policy seed pairs for every model. One development seed; confirmation is still required.", ha="center", fontsize=10, color="#4B5563")
fig.tight_layout(rect=[0, 0.05, 1, 0.92])
fig.savefig(OUT / "online_continuation_pilot.png", dpi=180, bbox_inches="tight")
plt.close(fig)

lines = [
    "# Online continuation pilot findings",
    "",
    "This is a single-development-seed diagnostic, not independent confirmation. Online training added 80,000 fresh transitions while preserving official DSRL losses and update ratios.",
    "",
    "| Model | K=1 mean return | Early termination |",
    "|---|---:|---:|",
]
for model in MODELS:
    lines.append(f"| {model} | {metrics[model]['return_mean']:.2f} | {100 * metrics[model]['early_termination_rate']:.1f}% |")
lines.extend([
    "",
    "| Contrast | Return change | Evaluation bootstrap 95% interval | Early-rate change |",
    "|---|---:|---:|---:|",
])
for name, row in contrasts.items():
    interval = row["return_change_evaluation_bootstrap_95pct_ci"]
    lines.append(f"| {name} | {row['return_mean_change']:+.2f} | [{interval[0]:+.2f}, {interval[1]:+.2f}] | {row['early_termination_rate_change']:+.2f} |")
lines.extend([
    "",
    f"Prespecified confirmation gate passed: **{gate['expand_to_confirmation']}**.",
    "",
    "The gate only controls whether seeds 3 and 4 will be trained. A positive development result is not evidence of generalization until the separate confirmation evaluation is complete.",
    "",
])
(OUT / "Online_Continuation_Pilot_Findings.md").write_text("\n".join(lines), encoding="utf-8")
print(json.dumps({"output": str(OUT), "primary": primary, "confirmation_gate": gate}, indent=2))
