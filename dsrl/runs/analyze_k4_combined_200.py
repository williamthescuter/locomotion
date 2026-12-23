"""Combine two disjoint 100-episode paired K1/K4 evaluations of the same model."""
import json
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parent
paths = [
    RUNS / "policy_confirmation_100" / "100k_seed1.json",
    RUNS / "conservative_policy_confirmation_100" / "100k_seed1.json",
]
datasets = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
assert len({d["checkpoint_sha256"] for d in datasets}) == 1
assert all(d["training_seed"] == 1 for d in datasets)
expected_ranges = [(14000, 26000), (15100, 28100)]
for data, (env_start, policy_start) in zip(datasets, expected_ranges):
    for method in ["stochastic_k1", "stochastic_k4"]:
        rows = data["method_results"][method]["episodes_data"]
        assert len(rows) == 100
        assert [(r["env_seed"], r["policy_seed"]) for r in rows] == [(env_start + i, policy_start + i) for i in range(100)]

batches = []
for label, data in zip(["batch_1_env_14000", "batch_2_env_15100"], datasets):
    k1 = data["method_results"]["stochastic_k1"]["episodes_data"]
    k4 = data["method_results"]["stochastic_k4"]["episodes_data"]
    batches.append((label, k1, k4))
all_k1 = [row for _, k1, _ in batches for row in k1]
all_k4 = [row for _, _, k4 in batches for row in k4]


def summarize(k1, k4):
    baseline_return = np.asarray([r["return"] for r in k1], dtype=np.float64)
    selected_return = np.asarray([r["return"] for r in k4], dtype=np.float64)
    baseline_early = np.asarray([r["raw_steps"] < 1000 for r in k1], dtype=np.float64)
    selected_early = np.asarray([r["raw_steps"] < 1000 for r in k4], dtype=np.float64)
    delta = selected_return - baseline_return
    early_delta = selected_early - baseline_early
    return {
        "episode_pairs": len(k1),
        "k1_return_mean": float(baseline_return.mean()),
        "k4_return_mean": float(selected_return.mean()),
        "k4_minus_k1_return": float(delta.mean()),
        "k1_early_termination_episodes": int(baseline_early.sum()),
        "k4_early_termination_episodes": int(selected_early.sum()),
        "k1_early_termination_rate": float(baseline_early.mean()),
        "k4_early_termination_rate": float(selected_early.mean()),
        "k4_minus_k1_early_termination_rate": float(early_delta.mean()),
        "k1_worst_20pct_return_mean": float(np.sort(baseline_return)[:max(1, len(k1)//5)].mean()),
        "k4_worst_20pct_return_mean": float(np.sort(selected_return)[:max(1, len(k1)//5)].mean()),
        "return_improved_episodes": int((delta > 1e-4).sum()),
        "return_worsened_episodes": int((delta < -1e-4).sum()),
        "early_terminations_prevented": int((early_delta == -1).sum()),
        "early_terminations_induced": int((early_delta == 1).sum()),
    }


def bootstrap(values, seed):
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(10000, len(values)))
    means = values[indices].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]

return_delta = np.asarray([b["return"] - a["return"] for a, b in zip(all_k1, all_k4)])
early_delta = np.asarray([(b["raw_steps"] < 1000) - (a["raw_steps"] < 1000) for a, b in zip(all_k1, all_k4)], dtype=np.float64)
report = {
    "scope": "Combined disjoint 200-seed-pair evaluation of ordinary K4 versus K1 for the same 100k seed1 checkpoint",
    "checkpoint_sha256": datasets[0]["checkpoint_sha256"],
    "per_batch": {label: summarize(k1, k4) for label, k1, k4 in batches},
    "combined": summarize(all_k1, all_k4),
    "combined_paired_uncertainty": {
        "k4_minus_k1_return_bootstrap_95pct_ci": bootstrap(return_delta, 7100),
        "k4_minus_k1_early_termination_rate_bootstrap_95pct_ci": bootstrap(early_delta, 7101),
    },
    "guardrails": [
        "Both batches use the same single training checkpoint; 200 episode pairs are not 200 independent training runs.",
        "The batches have disjoint environment and policy seed pairs and identical within-batch paired protocols.",
        "Bootstrap intervals describe evaluation-seed variability; batch heterogeneity and one-training-seed limitations remain.",
        "Early termination is the Walker environment proxy, not a video-annotated fall label.",
    ],
}
out = RUNS / "policy_confirmation_100" / "k4_combined_200_summary.json"
out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, indent=2))
