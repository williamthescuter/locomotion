"""Descriptive diagnostics for prevented and induced early terminations at 100k."""
import json
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parent
path = RUNS / "policy_confirmation_100" / "100k_seed1.json"
data = json.loads(path.read_text(encoding="utf-8"))
k1 = data["method_results"]["stochastic_k1"]["episodes_data"]
k4 = data["method_results"]["stochastic_k4"]["episodes_data"]
assert len(k1) == len(k4) == 100
assert [(r["env_seed"], r["policy_seed"]) for r in k1] == [(r["env_seed"], r["policy_seed"]) for r in k4]

rows = []
for baseline, selected in zip(k1, k4):
    baseline_early = baseline["raw_steps"] < 1000
    selected_early = selected["raw_steps"] < 1000
    if baseline_early and not selected_early:
        category = "prevented"
    elif not baseline_early and selected_early:
        category = "induced"
    elif baseline_early and selected_early:
        category = "both_early"
    else:
        category = "both_full_length"
    counts = selected["selected_candidate_index_counts"]
    rows.append({
        "episode_index": baseline["episode_index"],
        "category": category,
        "k1_return": baseline["return"],
        "k4_return": selected["return"],
        "return_change": selected["return"] - baseline["return"],
        "k4_early": selected_early,
        "k4_score_margin": selected["mean_candidate_score_margin"],
        "k4_twin_disagreement": selected["mean_twin_critic_disagreement"],
        "k4_baseline_candidate_fraction": counts[0] / selected["action_blocks"],
    })

categories = {}
for category in ["prevented", "induced", "both_early", "both_full_length"]:
    group = [r for r in rows if r["category"] == category]
    categories[category] = {
        "episodes": len(group),
        "mean_k1_return": float(np.mean([r["k1_return"] for r in group])),
        "mean_k4_return": float(np.mean([r["k4_return"] for r in group])),
        "mean_return_change": float(np.mean([r["return_change"] for r in group])),
        "mean_k4_score_margin": float(np.mean([r["k4_score_margin"] for r in group])),
        "mean_k4_twin_disagreement": float(np.mean([r["k4_twin_disagreement"] for r in group])),
        "mean_k4_baseline_candidate_fraction": float(np.mean([r["k4_baseline_candidate_fraction"] for r in group])),
    }


def mean_by_outcome(key):
    return {
        "k4_early": float(np.mean([r[key] for r in rows if r["k4_early"]])),
        "k4_full_length": float(np.mean([r[key] for r in rows if not r["k4_early"]])),
    }


def auc_high_predicts_early(key):
    positive = [r[key] for r in rows if r["k4_early"]]
    negative = [r[key] for r in rows if not r["k4_early"]]
    comparisons = [1.0 if p > n else 0.5 if p == n else 0.0 for p in positive for n in negative]
    return float(np.mean(comparisons))

report = {
    "scope": "Descriptive failure diagnostics from the completed 100k-seed1 paired 100-episode evaluation",
    "categories": categories,
    "k4_outcome_comparison": {
        key: {
            "means": mean_by_outcome(key),
            "auc_high_value_predicts_early_termination": auc_high_predicts_early(key),
        }
        for key in ["k4_score_margin", "k4_twin_disagreement", "k4_baseline_candidate_fraction"]
    },
    "guardrails": [
        "K4 diagnostics are averaged along the selected trajectory, which can itself change after selection; these are associations, not causal tests.",
        "The baseline-candidate fraction is exact for the stored K4 trajectory; candidate0 is numerically equal to same-seed K1 at a fresh state within 1e-5.",
        "AUC=0.5 means no ranking separation between early-terminated and full-length K4 episodes.",
    ],
}
out = RUNS / "policy_confirmation_100" / "100k_seed1_failure_diagnostics.json"
out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, indent=2))
