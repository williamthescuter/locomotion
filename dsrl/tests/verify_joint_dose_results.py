"""Independently recompute key joint-dose findings from downloaded raw episodes."""
import json
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
RUNS = PROJECT / "runs"
ACTOR = RUNS / "actor_dose_multiseed"
JOINT = RUNS / "joint_dose_multiseed"
HOLDOUT = RUNS / "joint_dose_holdout"
SEEDS = (2, 3, 4)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(root, seed, model, method="stochastic_k1", holdout=False):
    if holdout:
        path = root / f"seed{seed}/{model}_policy.json"
    else:
        path = root / f"seed{seed}/evaluation/{model}_policy.json"
    data = load(path)
    episodes = data["method_results"][method]["episodes_data"]
    env_start, policy_start = (73000, 74000) if holdout else (53000, 64000)
    assert len(episodes) == 100
    assert [(row["env_seed"], row["policy_seed"]) for row in episodes] == [
        (env_start + index, policy_start + index) for index in range(100)
    ]
    return episodes


def contrast(actor_rows, joint_rows):
    return_delta = np.array([b["return"] - a["return"] for a, b in zip(actor_rows, joint_rows)])
    early_delta = np.array([
        (b["raw_steps"] < 1000) - (a["raw_steps"] < 1000)
        for a, b in zip(actor_rows, joint_rows)
    ])
    return float(return_delta.mean()), float(early_delta.mean())


original = []
holdout = []
for seed in SEEDS:
    assert load(JOINT / f"seed{seed}/seed_validation.json")["passed"] is True
    assert load(HOLDOUT / f"seed{seed}/validation.json")["passed"] is True
    original.append(contrast(
        rows(ACTOR, seed, "actor_200k"),
        rows(JOINT, seed, "joint_200k"),
    ))
    holdout.append(contrast(
        rows(HOLDOUT, seed, "actor_200k", holdout=True),
        rows(HOLDOUT, seed, "joint_200k", holdout=True),
    ))

main_summary = load(JOINT / "analysis/joint_dose_summary.json")
holdout_summary = load(HOLDOUT / "analysis/joint_dose_holdout_summary.json")
primary_key = "primary_joint200k_k1_minus_actor200k_k1_return"
early_key = "primary_joint200k_k1_minus_actor200k_k1_early_termination_rate"
recomputed_original = [item[0] for item in original]
recomputed_holdout = [item[0] for item in holdout]
recomputed_early = [item[1] for item in original]
recomputed_holdout_early = [item[1] for item in holdout]
assert np.allclose(main_summary["cross_seed"][primary_key]["per_seed"], recomputed_original)
assert np.allclose(main_summary["cross_seed"][early_key]["per_seed"], recomputed_early)
assert np.allclose(holdout_summary["original_cross_seed"]["per_seed"], recomputed_original)
assert np.allclose(holdout_summary["holdout_cross_seed"]["per_seed"], recomputed_holdout)
for index, seed in enumerate(SEEDS):
    assert np.isclose(
        holdout_summary["per_seed"][str(seed)]["holdout"]["early_termination_rate_change"],
        recomputed_holdout_early[index],
    )

original_joint_episodes = 0
for seed in SEEDS:
    for model in ("joint_50k", "joint_200k"):
        for method in ("stochastic_k1", "stochastic_k4"):
            original_joint_episodes += len(rows(JOINT, seed, model, method))
assert original_joint_episodes == 1200
assert all(np.sign(recomputed_original) == np.sign(recomputed_holdout))

result = {
    "status": "PASS",
    "raw_original_joint_episodes_checked": original_joint_episodes,
    "raw_holdout_episodes_checked": 900,
    "original_joint_minus_actor_return_per_seed": recomputed_original,
    "original_joint_minus_actor_return_mean": float(np.mean(recomputed_original)),
    "holdout_joint_minus_actor_return_per_seed": recomputed_holdout,
    "holdout_joint_minus_actor_return_mean": float(np.mean(recomputed_holdout)),
    "original_early_termination_change_per_seed": recomputed_early,
    "holdout_early_termination_change_per_seed": recomputed_holdout_early,
    "same_direction_seed_count": 3,
}
print(json.dumps(result, indent=2))
