"""Record hashes of the actual joint-dose code and protocols before result inspection."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/joint_dose_multiseed/provenance_before_results.json"
FILES = [
    "joint_dose_protocol.json",
    "joint_dose_holdout_protocol.json",
    "dsrl/train_dsrl_joint_dose.py",
    "dsrl/evaluate_dsrl_candidates.py",
    "run_joint_dose_multiseed.sh",
    "run_joint_dose_holdout.sh",
    "run_joint_dose_followup.sh",
    "runs/analyze_joint_dose_multiseed.py",
    "runs/analyze_joint_dose_holdout.py",
]

records = {}
for relative in FILES:
    path = ROOT / relative
    payload = path.read_bytes()
    records[relative] = {"sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}

sources = {}
for seed in (2, 3, 4):
    actor_path = ROOT / f"runs/actor_dose_multiseed/seed{seed}/training/actor_dose_manifest.json"
    actor = json.loads(actor_path.read_text(encoding="utf-8"))
    sources[str(seed)] = {
        "actor_manifest_sha256": hashlib.sha256(actor_path.read_bytes()).hexdigest(),
        "source_checkpoint_sha256": actor["source_checkpoint_sha256"],
        "initial_replay_file_sha256": actor["initial_replay_file_sha256"],
        "actor_200k_checkpoint_sha256": actor["checkpoints"]["200000"]["sha256"],
    }

result = {
    "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    "stage": "before_joint_primary_results_observed",
    "files": records,
    "training_seed_inputs": sources,
}
if OUT.exists():
    raise FileExistsError(f"Refusing to overwrite provenance record: {OUT}")
OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"output": str(OUT), "files_hashed": len(records), "training_seeds": [2, 3, 4]}, indent=2))
