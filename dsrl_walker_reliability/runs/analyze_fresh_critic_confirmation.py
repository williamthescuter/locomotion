"""Compare action-critic ranking on identical fresh states after extended training."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUNS_DIR = Path(__file__).resolve().parent
CONFIRM_DIR = RUNS_DIR / "fresh_critic_confirmation"
DOSES = ["100k", "400k"]
N_BOOTSTRAP = 10000

models = {
    dose: json.loads((CONFIRM_DIR / f"{dose}_seed1.json").read_text(encoding="utf-8"))
    for dose in DOSES
}
original_training = json.loads((RUNS_DIR / "100k_seed1" / "pilot_verification.json").read_text(encoding="utf-8"))
extended_training = json.loads((RUNS_DIR / "400k_seed1" / "pilot_verification.json").read_text(encoding="utf-8"))
assert models["100k"]["checkpoint_sha256"] == original_training["checkpoints"][0]["sha256"]
assert models["400k"]["checkpoint_sha256"] == extended_training["checkpoints"][0]["sha256"]
for data in models.values():
    assert data["training_seed"] == 1
    assert data["states_completed"] == 32
    assert data["candidate_k"] == 4
    assert data["followups_per_candidate"] == 4
    assert len(data["states_data"]) == 32
for old_row, new_row in zip(models["100k"]["states_data"], models["400k"]["states_data"]):
    old_seeds = (old_row["env_seed"], old_row["candidate_policy_seed"], old_row["followup_policy_seeds"])
    new_seeds = (new_row["env_seed"], new_row["candidate_policy_seed"], new_row["followup_policy_seeds"])
    assert old_seeds == new_seeds
    assert old_row["env_seed"] == 13000 + old_row["state_index"]
    assert old_row["candidate_policy_seed"] == 24000 + old_row["state_index"]
    assert "candidate_action_chunks" in old_row and "candidate_action_chunks" in new_row


def candidate_diversity(row):
    actions = np.asarray(row["candidate_action_chunks"], dtype=np.float64)
    assert actions.shape[0] == 4
    differences = []
    for i in range(4):
        for j in range(i + 1, 4):
            differences.append(float(np.sqrt(np.mean((actions[i] - actions[j]) ** 2))))
    return float(np.mean(differences))


def state_values(data):
    rows = data["states_data"]
    return {
        "spearman": np.asarray([row["spearman_q_vs_actual"] for row in rows], dtype=np.float64),
        "regret_magnitude": -np.asarray([row["top1_regret_selected_minus_oracle"] for row in rows], dtype=np.float64),
        "selection_lift": np.asarray([row["selection_lift_over_candidate_pool_mean"] for row in rows], dtype=np.float64),
        "top1_accuracy": np.asarray([row["selected_is_actual_best"] for row in rows], dtype=np.float64),
        "pool_return": np.asarray([row["candidate_pool_mean_return"] for row in rows], dtype=np.float64),
        "oracle_return": np.asarray([row["oracle_actual_return"] for row in rows], dtype=np.float64),
        "actual_return_spread": np.asarray([np.ptp(row["actual_mean_returns"]) for row in rows], dtype=np.float64),
        "q_score_spread": np.asarray([np.ptp(row["scores_min_q"]) for row in rows], dtype=np.float64),
        "candidate_pairwise_rms": np.asarray([candidate_diversity(row) for row in rows], dtype=np.float64),
        "mean_twin_disagreement": np.asarray([np.mean(row["twin_disagreement_abs"]) for row in rows], dtype=np.float64),
    }


def summarize(data):
    values = state_values(data)
    rows = data["states_data"]
    return {
        "states": len(rows),
        "candidate_rollouts": len(rows) * 4 * 4,
        "mean_spearman": float(values["spearman"].mean()),
        "pairwise_concordance_rate": float(sum(row["pairwise_concordant"] for row in rows) / sum(row["pairwise_total"] for row in rows)),
        "top1_oracle_accuracy": float(values["top1_accuracy"].mean()),
        "mean_regret_magnitude": float(values["regret_magnitude"].mean()),
        "mean_selection_lift": float(values["selection_lift"].mean()),
        "mean_candidate_pool_return": float(values["pool_return"].mean()),
        "mean_oracle_return": float(values["oracle_return"].mean()),
        "mean_actual_return_spread": float(values["actual_return_spread"].mean()),
        "mean_q_score_spread": float(values["q_score_spread"].mean()),
        "mean_candidate_pairwise_action_rms": float(values["candidate_pairwise_rms"].mean()),
        "mean_twin_disagreement": float(values["mean_twin_disagreement"].mean()),
    }


def bootstrap_ci(old, new, pairwise=False):
    old = np.asarray(old, dtype=np.float64)
    new = np.asarray(new, dtype=np.float64)
    rng = np.random.default_rng(20261218)
    deltas = np.empty(N_BOOTSTRAP, dtype=np.float64)
    for index in range(N_BOOTSTRAP):
        selected = rng.integers(0, len(old), len(old))
        if pairwise:
            old_value = old[selected, 0].sum() / old[selected, 1].sum()
            new_value = new[selected, 0].sum() / new[selected, 1].sum()
        else:
            old_value = old[selected].mean()
            new_value = new[selected].mean()
        deltas[index] = new_value - old_value
    return [float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))]


values = {dose: state_values(data) for dose, data in models.items()}
changes = {}
for key in values["100k"]:
    delta = values["400k"][key] - values["100k"][key]
    changes[key] = {
        "mean_change_400k_minus_100k": float(delta.mean()),
        "paired_state_bootstrap_95pct_ci": bootstrap_ci(values["100k"][key], values["400k"][key]),
    }
old_pairs = np.asarray([[row["pairwise_concordant"], row["pairwise_total"]] for row in models["100k"]["states_data"]])
new_pairs = np.asarray([[row["pairwise_concordant"], row["pairwise_total"]] for row in models["400k"]["states_data"]])
changes["pairwise_concordance_rate"] = {
    "change_400k_minus_100k": summarize(models["400k"])["pairwise_concordance_rate"] - summarize(models["100k"])["pairwise_concordance_rate"],
    "paired_state_bootstrap_95pct_ci": bootstrap_ci(old_pairs, new_pairs, pairwise=True),
}

report = {
    "scope": "Fresh-state paired critic audit for one training-seed dose control; evaluation only",
    "validation": {
        "training_seed": 1,
        "states_per_model": 32,
        "candidates_per_state": 4,
        "paired_followups_per_candidate": 4,
        "candidate_rollouts_per_model": 512,
        "fresh_seed_ranges": {"environment": "13000..13031", "candidate_policy": "24000..24031", "followup_policy": "25000..25127"},
        "same_states_and_random_seeds_across_models": True,
        "checkpoint_hashes_verified": True,
    },
    "per_dose": {dose: summarize(data) for dose, data in models.items()},
    "paired_changes": changes,
    "interpretation_guardrails": [
        "Four paired follow-ups reduce Monte Carlo noise but do not recover exact expected Q values.",
        "DSRL's action critic includes an entropy-dependent policy objective, so ranking is more directly relevant than absolute Q calibration here.",
        "Candidate action RMS and oracle-headroom metrics diagnose coverage; they do not by themselves prove actor or critic causation.",
        "One training seed cannot establish a universal training-dose effect.",
        "Bootstrap intervals describe resampled state-level variability, not a substitute for more independent training seeds.",
    ],
}
(CONFIRM_DIR / "fresh_critic_confirmation_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

with (CONFIRM_DIR / "fresh_critic_confirmation_states.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    columns = ["dose", "state_index", "env_seed", "candidate_policy_seed", "selected_index", "oracle_index", *values["100k"].keys()]
    writer.writerow(columns)
    for dose in DOSES:
        for index, row in enumerate(models[dose]["states_data"]):
            writer.writerow([dose, index, row["env_seed"], row["candidate_policy_seed"], row["selected_index"], row["oracle_index"], *[values[dose][key][index] for key in values["100k"]]])

plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle("Fresh-state critic confirmation — seed 1", fontsize=18, fontweight="bold", y=0.985)
x = np.arange(2)
colors = ["#6B7280", "#2563EB"]
panels = [
    ("mean_spearman", "A. Q ranking correlation", "Mean Spearman (higher is better)", False),
    ("pairwise_concordance_rate", "B. Pairwise ordering accuracy", "Accuracy (higher is better)", True),
    ("mean_regret_magnitude", "C. Selection regret", "Oracle − selected (lower is better)", False),
    ("mean_candidate_pairwise_action_rms", "D. Candidate action diversity", "Pairwise action RMS (descriptive)", False),
]
for ax, (key, title, ylabel, percentage) in zip(axes.flat, panels):
    panel_values = [report["per_dose"][dose][key] for dose in DOSES]
    ax.bar(x, panel_values, color=colors, alpha=0.55, width=0.56)
    for index, value in enumerate(panel_values):
        label = f"{value:.1%}" if percentage else f"{value:.3f}" if key == "mean_spearman" else f"{value:.3f}" if key == "mean_candidate_pairwise_action_rms" else f"{value:.2f}"
        ax.text(index, value, label, ha="center", va="bottom" if value >= 0 else "top", fontweight="bold")
    if key == "mean_spearman":
        ax.axhline(0, color="#111827", linestyle="--", linewidth=1.2)
    if percentage:
        ax.axhline(0.5, color="#111827", linestyle="--", linewidth=1.2)
        ax.set_ylim(0, max(0.75, max(panel_values) * 1.2))
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x, ["100k raw steps", "400k raw steps"])
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.20)
fig.text(0.5, 0.015, "32 new states × 4 candidates × 4 paired follow-ups per model (1,024 rollouts total). Candidate diversity diagnoses coverage, not ranking accuracy.", ha="center", fontsize=10, color="#4B5563")
fig.tight_layout(rect=[0, 0.045, 1, 0.95])
fig.savefig(CONFIRM_DIR / "fresh_critic_confirmation_summary.png", dpi=180, bbox_inches="tight")
plt.close(fig)
print(json.dumps(report, indent=2))
