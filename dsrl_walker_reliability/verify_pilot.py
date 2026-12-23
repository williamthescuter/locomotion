#!/usr/bin/env python3
"""Validate a bounded DSRL pilot and summarize its measured runtime/logging."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    run_dir = Path(sys.argv[1]).resolve()
    final_path = run_dir / "checkpoint" / "final.zip"
    checkpoints = []
    for path in sorted((run_dir / "checkpoint").glob("*.zip")):
        with zipfile.ZipFile(path) as archive:
            corrupt_member = archive.testzip()
        checkpoints.append({
            "name": path.name,
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
            "zip_corrupt_member": corrupt_member,
        })

    config_path = run_dir / ".hydra" / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    scalar_series = {}
    for event_dir in sorted(path for path in run_dir.glob("SAC_*") if path.is_dir()):
        accumulator = EventAccumulator(str(event_dir), size_guidance={"scalars": 0})
        accumulator.Reload()
        for tag in accumulator.Tags().get("scalars", []):
            scalar_series[f"{event_dir.name}/{tag}"] = [
                {"step": item.step, "wall_time": item.wall_time, "value": item.value}
                for item in accumulator.Scalars(tag)
            ]

    required_scalars = [
        "SAC_1/train/actor_loss",
        "SAC_1/train/critic_loss",
        "SAC_1/train/noise_critic_loss",
    ]
    elapsed_seconds = final_path.stat().st_mtime - config_path.stat().st_mtime
    target_transitions = int(config["train"]["total_timesteps"])
    init_vector_steps = int(config["train"]["init_rollout_steps"])
    n_envs = int(config["env"]["n_envs"])
    act_steps = int(config["act_steps"])
    logged_steps = [point["step"] for series in scalar_series.values() for point in series]
    actual_transitions = max(logged_steps) if logged_steps else target_transitions
    training_vector_steps = actual_transitions // n_envs
    raw_training_steps = actual_transitions * act_steps
    raw_initial_steps = init_vector_steps * n_envs * act_steps
    result = {
        "run_dir": str(run_dir),
        "scope": "bounded official-parameter pilot; not a final performance comparison",
        "seed": int(config["seed"]),
        "algorithm": config["algorithm"],
        "environment": config["env_name"],
        "official_network_shape": [int(config["train"]["num_layers"]), int(config["train"]["layer_size"])],
        "utd": int(config["train"]["utd"]),
        "noise_critic_grad_steps": int(config["train"]["noise_critic_grad_steps"]),
        "target_summed_environment_transitions": target_transitions,
        "actual_summed_environment_transitions": actual_transitions,
        "training_vector_calls": training_vector_steps,
        "initial_rollout_vector_calls": init_vector_steps,
        "parallel_environments": n_envs,
        "action_chunk_steps": act_steps,
        "raw_training_environment_steps": raw_training_steps,
        "raw_initial_collection_environment_steps": raw_initial_steps,
        "raw_environment_steps_including_initial_collection": raw_training_steps + raw_initial_steps,
        "config_to_final_save_elapsed_seconds": elapsed_seconds,
        "checkpoint_count": len(checkpoints),
        "checkpoints": checkpoints,
        "scalar_series": scalar_series,
    }
    result["passed"] = (
        final_path.is_file()
        and all(item["zip_corrupt_member"] is None for item in checkpoints)
        and all(key in scalar_series for key in required_scalars)
        and elapsed_seconds > 0
    )
    output = run_dir / "pilot_verification.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
