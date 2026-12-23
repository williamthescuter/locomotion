#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HOME="$ROOT/.home"
export PATH="$ROOT/.venv/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:$ROOT/vendor/glew/usr/lib/x86_64-linux-gnu:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"
export D4RL_SUPPRESS_IMPORT_ERROR=1
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

OUT="$ROOT/runs/online_continuation_pilot"
if [[ -e "$OUT" ]]; then
  printf 'Refusing to reuse online pilot output: %s\n' "$OUT" >&2
  exit 1
fi
mkdir -p "$OUT/seed2/evaluation"
cp "$ROOT/online_continuation_pilot_protocol.json" "$OUT/protocol.json"
SOURCE_ROOT="$ROOT/runs/critic_continuation_multiseed/seed2"
RUN="$(cat "$SOURCE_ROOT/run_path.txt")"
CONFIG="$RUN/.hydra/config.yaml"
SOURCE="$RUN/checkpoint/final.zip"
REPLAY="$SOURCE_ROOT/continuation/shared_initial_replay.npz"

printf 'ONLINE PILOT TRAINING START at %s\n' "$(date -Is)"
cd "$ROOT/dsrl"
"$ROOT/.venv/bin/python" train_dsrl_online_continuation.py \
  --config "$CONFIG" \
  --checkpoint "$SOURCE" \
  --initial-replay "$REPLAY" \
  --output-dir "$OUT/seed2/training" \
  --seed 2 \
  --total-new-steps 80000 \
  --checkpoint-new-steps 40000 80000 \
  --log-every 4000 \
  > "$OUT/seed2/online_training.log" 2>&1
printf 'ONLINE PILOT TRAINING DONE at %s\n' "$(date -Is)"

for MODEL in source_0 actor_200k_fixed joint_200k_fixed online_40k online_80k; do
  case "$MODEL" in
    source_0) CHECKPOINT="$SOURCE" ;;
    actor_200k_fixed) CHECKPOINT="$ROOT/runs/actor_dose_multiseed/seed2/training/actor_200000.zip" ;;
    joint_200k_fixed) CHECKPOINT="$ROOT/runs/joint_dose_multiseed/seed2/training/joint_200000.zip" ;;
    online_40k) CHECKPOINT="$OUT/seed2/training/online_40000.zip" ;;
    online_80k) CHECKPOINT="$OUT/seed2/training/online_80000.zip" ;;
  esac
  test -f "$CHECKPOINT"
  printf 'ONLINE PILOT %s EVALUATION START at %s\n' "$MODEL" "$(date -Is)"
  "$ROOT/.venv/bin/python" evaluate_dsrl_candidates.py \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --output "$OUT/seed2/evaluation/${MODEL}_policy.json" \
    --episodes 100 \
    --methods stochastic_k1 \
    --env-seed-start 83000 \
    --policy-seed-start 84000 \
    > "$OUT/seed2/evaluation/${MODEL}_policy.log" 2>&1
  printf 'ONLINE PILOT %s EVALUATION DONE at %s\n' "$MODEL" "$(date -Is)"
done

"$ROOT/.venv/bin/python" - "$ROOT" "$OUT" <<'PY'
import json
from pathlib import Path
import sys
root, out = Path(sys.argv[1]), Path(sys.argv[2])
online = json.loads((out / "seed2/training/online_continuation_manifest.json").read_text())
actor = json.loads((root / "runs/actor_dose_multiseed/seed2/training/actor_dose_manifest.json").read_text())
joint = json.loads((root / "runs/joint_dose_multiseed/seed2/training/joint_dose_manifest.json").read_text())
assert online["new_environment_transitions"] == 80000
assert online["new_replay_transitions"] == 80000
assert abs(online["actor_updates_added"] - 200000) <= 20
expected = {
    "source_0": actor["source_checkpoint_sha256"],
    "actor_200k_fixed": actor["checkpoints"]["200000"]["sha256"],
    "joint_200k_fixed": joint["checkpoints"]["200000"]["sha256"],
    "online_40k": online["checkpoints"]["40000"]["sha256"],
    "online_80k": online["checkpoints"]["80000"]["sha256"],
}
for model, expected_hash in expected.items():
    policy = json.loads((out / f"seed2/evaluation/{model}_policy.json").read_text())
    assert policy["training_seed"] == 2
    assert policy["checkpoint_sha256"] == expected_hash
    rows = policy["method_results"]["stochastic_k1"]["episodes_data"]
    assert len(rows) == 100
    assert [(r["env_seed"], r["policy_seed"]) for r in rows] == [
        (83000 + i, 84000 + i) for i in range(100)
    ]
validation = {
    "passed": True,
    "training_seed": 2,
    "new_environment_transitions": online["new_environment_transitions"],
    "actor_updates_added": online["actor_updates_added"],
    "noise_critic_updates_added": online["noise_critic_updates_added"],
    "checkpoint_sha256": expected,
    "episodes_per_model": 100,
    "total_evaluation_episodes": 500,
    "evaluation_seeds": {"environment": "83000..83099", "policy": "84000..84099"},
}
(out / "seed2/validation.json").write_text(json.dumps(validation, indent=2) + "\n")
print(json.dumps(validation, indent=2))
PY
printf 'ONLINE PILOT ALL STAGES COMPLETE at %s\n' "$(date -Is)"
