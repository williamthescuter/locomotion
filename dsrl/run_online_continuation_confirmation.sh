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

OUT="$ROOT/runs/online_continuation_confirmation"
PILOT="$ROOT/runs/online_continuation_pilot"
if [[ -e "$OUT" ]]; then
  printf 'Refusing to reuse online confirmation output: %s\n' "$OUT" >&2
  exit 1
fi
mkdir -p "$OUT"
cp "$ROOT/online_continuation_pilot_protocol.json" "$OUT/protocol.json"

for SEED in 3 4; do
  SOURCE_ROOT="$ROOT/runs/critic_continuation_multiseed/seed${SEED}"
  RUN="$(cat "$SOURCE_ROOT/run_path.txt")"
  CONFIG="$RUN/.hydra/config.yaml"
  SOURCE="$RUN/checkpoint/final.zip"
  REPLAY="$SOURCE_ROOT/continuation/shared_initial_replay.npz"
  mkdir -p "$OUT/seed${SEED}"
  printf 'CONFIRMATION SEED %s ONLINE TRAINING START at %s\n' "$SEED" "$(date -Is)"
  cd "$ROOT/dsrl"
  "$ROOT/.venv/bin/python" train_dsrl_online_continuation.py \
    --config "$CONFIG" \
    --checkpoint "$SOURCE" \
    --initial-replay "$REPLAY" \
    --output-dir "$OUT/seed${SEED}/training" \
    --seed "$SEED" \
    --total-new-steps 80000 \
    --checkpoint-new-steps 40000 80000 \
    --log-every 4000 \
    > "$OUT/seed${SEED}/online_training.log" 2>&1
  printf 'CONFIRMATION SEED %s ONLINE TRAINING DONE at %s\n' "$SEED" "$(date -Is)"
done

for SEED in 2 3 4; do
  SOURCE_ROOT="$ROOT/runs/critic_continuation_multiseed/seed${SEED}"
  RUN="$(cat "$SOURCE_ROOT/run_path.txt")"
  CONFIG="$RUN/.hydra/config.yaml"
  SOURCE="$RUN/checkpoint/final.zip"
  if [[ "$SEED" -eq 2 ]]; then
    ONLINE="$PILOT/seed2/training/online_80000.zip"
  else
    ONLINE="$OUT/seed${SEED}/training/online_80000.zip"
  fi
  mkdir -p "$OUT/seed${SEED}/evaluation"
  for MODEL in source_0 online_80k; do
    if [[ "$MODEL" == "source_0" ]]; then CHECKPOINT="$SOURCE"; else CHECKPOINT="$ONLINE"; fi
    test -f "$CHECKPOINT"
    printf 'CONFIRMATION SEED %s %s EVALUATION START at %s\n' "$SEED" "$MODEL" "$(date -Is)"
    cd "$ROOT/dsrl"
    "$ROOT/.venv/bin/python" evaluate_dsrl_candidates.py \
      --config "$CONFIG" \
      --checkpoint "$CHECKPOINT" \
      --output "$OUT/seed${SEED}/evaluation/${MODEL}_policy.json" \
      --episodes 100 \
      --methods stochastic_k1 \
      --env-seed-start 93000 \
      --policy-seed-start 94000 \
      > "$OUT/seed${SEED}/evaluation/${MODEL}_policy.log" 2>&1
    printf 'CONFIRMATION SEED %s %s EVALUATION DONE at %s\n' "$SEED" "$MODEL" "$(date -Is)"
  done

  "$ROOT/.venv/bin/python" - "$ROOT" "$OUT" "$PILOT" "$SEED" <<'PY'
import json
from pathlib import Path
import sys
root, out, pilot, seed = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
actor = json.loads((root / f"runs/actor_dose_multiseed/seed{seed}/training/actor_dose_manifest.json").read_text())
manifest_path = pilot / "seed2/training/online_continuation_manifest.json" if seed == 2 else out / f"seed{seed}/training/online_continuation_manifest.json"
online = json.loads(manifest_path.read_text())
assert online["new_environment_transitions"] == 80000
assert online["new_replay_transitions"] == 80000
assert abs(online["actor_updates_added"] - 200000) <= 20
expected = {
    "source_0": actor["source_checkpoint_sha256"],
    "online_80k": online["checkpoints"]["80000"]["sha256"],
}
for model, expected_hash in expected.items():
    policy = json.loads((out / f"seed{seed}/evaluation/{model}_policy.json").read_text())
    assert policy["training_seed"] == seed
    assert policy["checkpoint_sha256"] == expected_hash
    rows = policy["method_results"]["stochastic_k1"]["episodes_data"]
    assert len(rows) == 100
    assert [(r["env_seed"], r["policy_seed"]) for r in rows] == [
        (93000 + i, 94000 + i) for i in range(100)
    ]
validation = {
    "passed": True,
    "training_seed": seed,
    "new_environment_transitions": online["new_environment_transitions"],
    "actor_updates_added": online["actor_updates_added"],
    "noise_critic_updates_added": online["noise_critic_updates_added"],
    "checkpoint_sha256": expected,
    "episodes_per_model": 100,
    "evaluation_seeds": {"environment": "93000..93099", "policy": "94000..94099"},
}
(out / f"seed{seed}/validation.json").write_text(json.dumps(validation, indent=2) + "\n")
PY
  printf 'CONFIRMATION SEED %s ALL STAGES COMPLETE at %s\n' "$SEED" "$(date -Is)"
done
printf 'ONLINE CONFIRMATION ALL SEEDS COMPLETE at %s\n' "$(date -Is)"
