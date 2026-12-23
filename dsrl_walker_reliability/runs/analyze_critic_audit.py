import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUNS_DIR = Path(__file__).resolve().parent
SEEDS = [1, 2, 3]
COLORS = {1: "#2563EB", 2: "#7C3AED", 3: "#059669"}


def rankdata(values):
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0 + 1.0
        start = end
    return ranks


def correlation(left, right):
    if np.std(left) == 0 or np.std(right) == 0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


models = {}
for seed in SEEDS:
    path = RUNS_DIR / f"critic_audit_seed{seed}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    development = json.loads((RUNS_DIR / f"candidate_eval_seed{seed}.json").read_text(encoding="utf-8"))
    assert data["training_seed"] == seed
    assert data["checkpoint_sha256"] == development["checkpoint_sha256"]
    assert data["states_completed"] == 16
    assert len(data["states_data"]) == 16
    assert data["candidate_k"] == 4
    assert data["followups_per_candidate"] == 2
    assert [(r["env_seed"], r["candidate_policy_seed"]) for r in data["states_data"]] == [(12000 + i, 22000 + i) for i in range(16)]
    models[seed] = data

per_seed = {}
for seed, data in models.items():
    rows = data["states_data"]
    mean_disagreement = np.array([np.mean(row["twin_disagreement_abs"]) for row in rows])
    regret_magnitude = -np.array([row["top1_regret_selected_minus_oracle"] for row in rows])
    per_seed[seed] = {
        **data["summary"],
        "top1_regret_magnitude_oracle_minus_selected": float(regret_magnitude.mean()),
        "mean_twin_critic_disagreement": float(mean_disagreement.mean()),
        "state_disagreement_vs_regret_pearson": correlation(mean_disagreement, regret_magnitude),
        "state_disagreement_vs_regret_spearman": correlation(rankdata(mean_disagreement), rankdata(regret_magnitude)),
    }

pooled_rows = [row for seed in SEEDS for row in models[seed]["states_data"]]
pooled_spearman = np.array([row["spearman_q_vs_actual"] for row in pooled_rows])
pooled_regret_magnitude = -np.array([row["top1_regret_selected_minus_oracle"] for row in pooled_rows])
pooled_disagreement = np.array([np.mean(row["twin_disagreement_abs"]) for row in pooled_rows])
pooled = {
    "states": len(pooled_rows),
    "candidate_rollouts": sum(models[seed]["summary"]["candidate_rollouts"] for seed in SEEDS),
    "mean_spearman_per_state": float(pooled_spearman.mean()),
    "median_spearman_per_state": float(np.median(pooled_spearman)),
    "pairwise_concordance_rate": float(sum(row["pairwise_concordant"] for row in pooled_rows) / sum(row["pairwise_total"] for row in pooled_rows)),
    "top1_oracle_accuracy": float(np.mean([row["selected_is_actual_best"] for row in pooled_rows])),
    "mean_top1_regret": float(np.mean([row["top1_regret_selected_minus_oracle"] for row in pooled_rows])),
    "mean_selection_lift_over_candidate_pool": float(np.mean([row["selection_lift_over_candidate_pool_mean"] for row in pooled_rows])),
    "mean_candidate_pool_return": float(np.mean([row["candidate_pool_mean_return"] for row in pooled_rows])),
    "mean_oracle_return": float(np.mean([row["oracle_actual_return"] for row in pooled_rows])),
    "state_disagreement_vs_regret_pearson": correlation(pooled_disagreement, pooled_regret_magnitude),
    "state_disagreement_vs_regret_spearman": correlation(rankdata(pooled_disagreement), rankdata(pooled_regret_magnitude)),
}

report = {
    "scope": "Fresh-state action-critic ranking audit for three independently trained DSRL models",
    "validation": {
        "checkpoint_hashes_match_candidate_evaluations": True,
        "states_per_model": 16,
        "candidates_per_state": 4,
        "followups_per_candidate": 2,
        "total_candidate_rollouts": pooled["candidate_rollouts"],
        "same_initial_state_verified_by_evaluation_script": True,
        "common_followup_policy_seeds_across_candidates": True,
    },
    "practical_usefulness_standard": {
        "ranking_above_chance": "Spearman > 0 and pairwise concordance > 50%",
        "selection_beats_random_candidate": "Selected actual return minus candidate-pool mean > 0",
        "top1_above_chance": "Top-1 accuracy > 25% for four candidates",
        "robustness": "The direction should hold for all three independently trained models",
        "note": "These are diagnostic criteria, not guarantees of downstream episode improvement.",
    },
    "chance_reference": {"spearman": 0.0, "pairwise_concordance": 0.5, "top1_accuracy_k4": 0.25},
    "per_training_seed": per_seed,
    "pooled_48_state_descriptive": pooled,
    "ground_truth_limitation": "Two paired Monte Carlo follow-ups per candidate reduce randomness but do not estimate the full expected Q exactly. Ranking diagnostics are more reliable here than absolute Q calibration because DSRL training also includes an entropy term.",
}
(RUNS_DIR / "critic_ranking_audit_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

with (RUNS_DIR / "critic_ranking_audit_states.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["training_seed", "state_index", "env_seed", "selected_index", "oracle_index", "spearman", "pairwise_concordant", "pairwise_total", "top1_regret", "selection_lift_over_pool", "mean_twin_disagreement", "selected_actual_return", "oracle_actual_return", "pool_mean_return"])
    for seed in SEEDS:
        for row in models[seed]["states_data"]:
            writer.writerow([seed, row["state_index"] + 1, row["env_seed"], row["selected_index"], row["oracle_index"], row["spearman_q_vs_actual"], row["pairwise_concordant"], row["pairwise_total"], row["top1_regret_selected_minus_oracle"], row["selection_lift_over_candidate_pool_mean"], np.mean(row["twin_disagreement_abs"]), row["selected_actual_return"], row["oracle_actual_return"], row["candidate_pool_mean_return"]])

plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Does the action critic rank candidates correctly?", fontsize=18, fontweight="bold", y=0.985)
x = np.arange(3)

for index, seed in enumerate(SEEDS):
    values = [row["spearman_q_vs_actual"] for row in models[seed]["states_data"]]
    jitter = np.linspace(-0.09, 0.09, len(values))
    axes[0, 0].scatter(np.full(len(values), index) + jitter, values, color=COLORS[seed], alpha=0.65, s=35)
    axes[0, 0].scatter(index, np.mean(values), color=COLORS[seed], marker="D", s=90, edgecolor="black", linewidth=0.6, zorder=5)
axes[0, 0].axhline(0, color="#111827", linestyle="--", linewidth=1.2, label="Random ranking = 0")
axes[0, 0].set_xticks(x, [f"Model seed {s}" for s in SEEDS])
axes[0, 0].set_ylabel("Spearman correlation per state")
axes[0, 0].set_title("A. Q ranking vs realized-return ranking")
axes[0, 0].legend(loc="best")

concordance = [per_seed[seed]["pairwise_concordance_rate"] for seed in SEEDS]
axes[0, 1].bar(x, concordance, color=[COLORS[s] for s in SEEDS], alpha=0.55, width=0.58)
axes[0, 1].axhline(0.5, color="#111827", linestyle="--", linewidth=1.2, label="Chance = 50%")
for index, value in enumerate(concordance):
    axes[0, 1].text(index, value, f"{value:.1%}", ha="center", va="bottom", fontweight="bold")
axes[0, 1].set_ylim(0, 1)
axes[0, 1].set_xticks(x, [f"Model seed {s}" for s in SEEDS])
axes[0, 1].set_ylabel("Pairwise concordance")
axes[0, 1].set_title("B. Pairwise ordering accuracy")
axes[0, 1].legend(loc="best")

width = 0.24
for offset, key, label in [(-width, "mean_candidate_pool_return", "Candidate-pool mean"), (0, None, "Critic selected"), (width, "mean_oracle_return", "Oracle best")]:
    if key is None:
        values = [per_seed[seed]["mean_candidate_pool_return"] + per_seed[seed]["mean_selection_lift_over_candidate_pool"] for seed in SEEDS]
    else:
        values = [per_seed[seed][key] for seed in SEEDS]
    axes[1, 0].bar(x + offset, values, width=width, label=label)
axes[1, 0].set_xticks(x, [f"Model seed {s}" for s in SEEDS])
axes[1, 0].set_ylabel("Mean realized discounted return")
axes[1, 0].set_title("C. Does critic selection beat a random candidate?")
axes[1, 0].legend(loc="best", fontsize=9)

regrets = [per_seed[seed]["top1_regret_magnitude_oracle_minus_selected"] for seed in SEEDS]
axes[1, 1].bar(x, regrets, color=[COLORS[s] for s in SEEDS], alpha=0.55, width=0.58)
for index, value in enumerate(regrets):
    axes[1, 1].text(index, value, f"{value:.1f}", ha="center", va="bottom", fontweight="bold")
axes[1, 1].set_xticks(x, [f"Model seed {s}" for s in SEEDS])
axes[1, 1].set_ylabel("Oracle return − critic-selected return")
axes[1, 1].set_title("D. Selection regret (lower is better)")

for ax in axes.flat:
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.16)
fig.text(0.5, 0.015, "16 fresh states per model × 4 candidates × 2 paired follow-ups. Diamonds in A show per-model means. Oracle is the best candidate by realized mean return.", ha="center", fontsize=10, color="#4B5563")
fig.tight_layout(rect=[0, 0.045, 1, 0.95])
fig.savefig(RUNS_DIR / "critic_ranking_audit_summary.png", dpi=180, bbox_inches="tight")
plt.close(fig)

print(json.dumps({"per_seed": per_seed, "pooled": pooled}, indent=2))
