#!/usr/bin/env python3
"""Verify smoke artifacts without interpreting them as scientific performance."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    run_dir = Path(sys.argv[1]).resolve()
    checkpoints = []
    for path in sorted((run_dir / "checkpoint").glob("*.zip")):
        with zipfile.ZipFile(path) as archive:
            corrupt_member = archive.testzip()
        checkpoints.append(
            {
                "name": path.name,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
                "zip_corrupt_member": corrupt_member,
            }
        )
    event_dirs = sorted(path for path in run_dir.glob("SAC_*") if path.is_dir())
    scalars = {}
    for event_dir in event_dirs:
        accumulator = EventAccumulator(str(event_dir), size_guidance={"scalars": 0})
        accumulator.Reload()
        for tag in accumulator.Tags().get("scalars", []):
            values = accumulator.Scalars(tag)
            scalars[f"{event_dir.name}/{tag}"] = [
                {"step": value.step, "wall_time": value.wall_time, "value": value.value}
                for value in values
            ]
    result = {
        "run_dir": str(run_dir),
        "scope": "infrastructure smoke test only; not a scientific performance result",
        "checkpoint_count": len(checkpoints),
        "checkpoints": checkpoints,
        "scalar_series": scalars,
    }
    result["passed"] = (
        any(item["name"] == "final.zip" for item in checkpoints)
        and all(item["zip_corrupt_member"] is None for item in checkpoints)
        and len(scalars) > 0
    )
    output = run_dir / "verification.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
