"""Synthetic end-to-end validation of the two joint-dose analysis scripts."""
from __future__ import annotations

import hashlib
import json
import runpy
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

PROJECT = Path(__file__).resolve().parents[1]
SEEDS = (2, 3, 4)
MODELS = ("source_0", "actor_50k", "actor_200k", "joint_50k", "joint_200k")
OFFSETS = {"source_0": 0, "actor_50k": 50, "actor_200k": 100, "joint_50k": 130, "joint_200k": 180}


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def policy(seed: int, model: str, env_start: int, policy_start: int, methods: tuple[str, ...]) -> dict:
    method_results = {}
    for method_index, method in enumerate(methods):
        episodes = []
        for index in range(100):
            episodes.append({
                "env_seed": env_start + index,
                "policy_seed": policy_start + index,
                "return": 1000 + seed * 10 + OFFSETS[model] + index + method_index * 0.25,
                "raw_steps": 500 if (index + seed) % 25 == 0 else 1000,
            })
        method_results[method] = {"episodes_data": episodes}
    return {
        "training_seed": seed,
        "checkpoint_sha256": digest(f"{seed}/{model}"),
        "method_results": method_results,
    }


def build_fixture(runs: Path) -> None:
    write_json(runs / "joint_dose_multiseed/protocol.json", {
        "protocol_version": 1,
        "status": "fixed_before_training",
        "independent_training_seeds": list(SEEDS),
        "joint_optimization": {"doses": [0, 50000, 200000]},
        "primary_endpoint": "K=1 paired mean return difference: joint_200k minus actor_200k",
        "guardrails": ["synthetic test"],
    })
    write_json(runs / "joint_dose_holdout/protocol.json", {
        "status": "fixed_before_joint_results_observed",
        "evaluation": {
            "new_full_episodes": 900,
            "environment_seeds": "73000..73099",
            "policy_seeds": "74000..74099",
        },
        "guardrails": ["synthetic test"],
    })

    for seed in SEEDS:
        actor_root = runs / f"actor_dose_multiseed/seed{seed}"
        joint_root = runs / f"joint_dose_multiseed/seed{seed}"
        holdout_root = runs / f"joint_dose_holdout/seed{seed}"
        common = {
            "source_checkpoint_sha256": digest(f"{seed}/source_0"),
            "initial_replay_file_sha256": digest(f"replay/{seed}"),
            "new_environment_interactions": 0,
        }
        write_json(actor_root / "training/actor_dose_manifest.json", common | {
            "checkpoints": {
                "50000": {"sha256": digest(f"{seed}/actor_50k")},
                "200000": {"sha256": digest(f"{seed}/actor_200k")},
            },
        })
        write_json(joint_root / "training/joint_dose_manifest.json", common | {
            "actor_updates_completed": 200000,
            "official_action_critic_updates_added": 200000,
            "noise_critic_updates_added": 100000,
            "replay_unchanged": True,
            "updated": ["actor", "action_critic", "noise_critic"],
            "unchanged": {"actor": False, "action_critic": False, "noise_critic": False},
            "checkpoints": {
                "50000": {"sha256": digest(f"{seed}/joint_50k")},
                "200000": {"sha256": digest(f"{seed}/joint_200k")},
            },
        })
        write_json(actor_root / "seed_validation.json", {"passed": True})
        write_json(joint_root / "seed_validation.json", {"passed": True})
        write_json(holdout_root / "validation.json", {"passed": True})

        for model in MODELS:
            root = joint_root if model.startswith("joint") else actor_root
            write_json(root / f"evaluation/{model}_policy.json", policy(
                seed, model, 53000, 64000, ("stochastic_k1", "stochastic_k4")
            ))
        for model in ("source_0", "actor_200k", "joint_200k"):
            write_json(holdout_root / f"{model}_policy.json", policy(
                seed, model, 73000, 74000, ("stochastic_k1",)
            ))


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="joint_dose_analysis_test_", dir=PROJECT / "tests") as temp_dir:
        root = Path(temp_dir)
        runs = root / "runs"
        runs.mkdir()
        build_fixture(runs)
        for name in ("analyze_joint_dose_multiseed.py", "analyze_joint_dose_holdout.py"):
            target = runs / name
            target.write_text((PROJECT / "runs" / name).read_text(encoding="utf-8"), encoding="utf-8")
            runpy.run_path(str(target), run_name="__main__")

        primary = json.loads((runs / "joint_dose_multiseed/analysis/joint_dose_summary.json").read_text())
        holdout = json.loads((runs / "joint_dose_holdout/analysis/joint_dose_holdout_summary.json").read_text())
        primary_key = "primary_joint200k_k1_minus_actor200k_k1_return"
        assert primary["cross_seed"][primary_key]["per_seed"] == [80.0, 80.0, 80.0]
        assert holdout["original_cross_seed"]["per_seed"] == [80.0, 80.0, 80.0]
        assert holdout["holdout_cross_seed"]["per_seed"] == [80.0, 80.0, 80.0]
        assert holdout["replication"]["same_direction_seed_count"] == 3
        expected = (
            runs / "joint_dose_multiseed/analysis/joint_dose_primary.png",
            runs / "joint_dose_multiseed/analysis/Joint_Dose_Findings.md",
            runs / "joint_dose_holdout/analysis/joint_dose_holdout_replication.png",
            runs / "joint_dose_holdout/analysis/Joint_Dose_Holdout_Findings.md",
        )
        assert all(path.is_file() and path.stat().st_size > 0 for path in expected)
        print("PASS: both analyses produced correct paired effects, replication summaries, figures and reports")

    for failure_mode in ("checkpoint_hash", "evaluation_seed_pair"):
        with tempfile.TemporaryDirectory(prefix="joint_dose_negative_test_", dir=PROJECT / "tests") as temp_dir:
            runs = Path(temp_dir) / "runs"
            runs.mkdir()
            build_fixture(runs)
            target = runs / "analyze_joint_dose_holdout.py"
            target.write_text((PROJECT / "runs" / target.name).read_text(encoding="utf-8"), encoding="utf-8")
            policy_path = runs / "joint_dose_holdout/seed2/actor_200k_policy.json"
            tampered = json.loads(policy_path.read_text(encoding="utf-8"))
            if failure_mode == "checkpoint_hash":
                tampered["checkpoint_sha256"] = digest("wrong-checkpoint")
            else:
                tampered["method_results"]["stochastic_k1"]["episodes_data"][0]["env_seed"] = 99999
            write_json(policy_path, tampered)
            try:
                runpy.run_path(str(target), run_name="__main__")
            except AssertionError:
                pass
            else:
                raise AssertionError(f"Analyzer failed to reject tampered {failure_mode}")
            assert not (runs / "joint_dose_holdout/analysis").exists()
            print(f"PASS: analyzer rejected tampered {failure_mode} before producing a report")


if __name__ == "__main__":
    main()
