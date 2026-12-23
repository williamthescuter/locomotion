"""Validate real actor-arm inputs without inspecting policy outcomes."""
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "runs" / "actor_dose_multiseed"
SEEDS = (2, 3, 4)
MODELS = ("source_0", "actor_50k", "actor_200k")
METHODS = ("stochastic_k1", "stochastic_k4")

checks = []
for seed in SEEDS:
    seed_root = ROOT / f"seed{seed}"
    manifest = json.loads((seed_root / "training" / "actor_dose_manifest.json").read_text(encoding="utf-8"))
    validation = json.loads((seed_root / "seed_validation.json").read_text(encoding="utf-8"))
    assert validation["passed"] is True
    assert manifest["new_environment_interactions"] == 0
    expected_hashes = {
        "source_0": manifest["source_checkpoint_sha256"],
        "actor_50k": manifest["checkpoints"]["50000"]["sha256"],
        "actor_200k": manifest["checkpoints"]["200000"]["sha256"],
    }
    episode_count = 0
    for model in MODELS:
        data = json.loads((seed_root / "evaluation" / f"{model}_policy.json").read_text(encoding="utf-8"))
        assert data["training_seed"] == seed
        assert data["checkpoint_sha256"] == expected_hashes[model]
        for method in METHODS:
            rows = data["method_results"][method]["episodes_data"]
            assert len(rows) == 100
            assert [(row["env_seed"], row["policy_seed"]) for row in rows] == [
                (53000 + index, 64000 + index) for index in range(100)
            ]
            episode_count += len(rows)
    assert episode_count == 600
    checks.append({
        "seed": seed,
        "validation_passed": True,
        "checkpoint_hashes_match": True,
        "paired_episodes": episode_count,
        "new_environment_interactions_during_training": 0,
    })

print(json.dumps({"status": "PASS", "actor_arm": checks, "total_episodes_checked": 1800}, indent=2))
