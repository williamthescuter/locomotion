#!/usr/bin/env bash
# Matched 20k-transition continuations from the same immutable 400k checkpoint.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HOME="$ROOT/.home"
export PATH="$ROOT/.venv/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:$ROOT/vendor/glew/usr/lib/x86_64-linux-gnu:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"
export D4RL_SUPPRESS_IMPORT_ERROR=1
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

OUT="$ROOT/runs/critic_continuation_20k"
if [[ -e "$OUT" ]]; then
  printf 'Refusing to reuse formal directory: %s\n' "$OUT" >&2
  exit 1
fi
mkdir -p "$OUT"
RUN="$(cat "$ROOT/runs/400k_seed1/run_path.txt")"
CONFIG="$ROOT/runs/400k_seed1/config.yaml"
CHECKPOINT="$RUN/checkpoint/final.zip"
SHARED_REPLAY="$OUT/shared_initial_replay.npz"
cd "$ROOT/dsrl"
for MODE in critic_only joint; do
  printf 'START %s formal continuation at %s\n' "$MODE" "$(date -Is)"
  if [[ "$MODE" == critic_only ]]; then
    REPLAY_ARGS=(--initial-replay-out "$SHARED_REPLAY")
  else
    REPLAY_ARGS=(--initial-replay-in "$SHARED_REPLAY")
  fi
  "$ROOT/.venv/bin/python" train_dsrl_critic_continuation.py \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --output-dir "$OUT/$MODE" \
    --mode "$MODE" \
    --extra-timesteps 20000 \
    --init-rollout-steps 2001 \
    --save-freq 1250 \
    --replay-buffer-size 200000 \
    "${REPLAY_ARGS[@]}" \
    > "$OUT/${MODE}.log" 2>&1
  printf 'DONE %s formal continuation at %s\n' "$MODE" "$(date -Is)"
done
"$ROOT/.venv/bin/python" - "$OUT" <<'PY'
import json
from pathlib import Path
import sys
import zipfile
out = Path(sys.argv[1])
a = json.loads((out / "critic_only" / "continuation_manifest.json").read_text())
b = json.loads((out / "joint" / "continuation_manifest.json").read_text())
assert a["source_checkpoint_sha256"] == b["source_checkpoint_sha256"] == "d1de3e351042a501946156a66aa12c0643fec681eb262306da07ca6f8c3cfdbb"
assert a["actual_extra_summed_transitions"] == b["actual_extra_summed_transitions"] == 20000
assert a["actual_extra_raw_environment_steps"] == b["actual_extra_raw_environment_steps"] == 80000
assert a["extra_critic_gradient_updates"] == b["extra_critic_gradient_updates"] == 50000
assert a["initial_buffer_size"] == b["initial_buffer_size"] == 2001
assert a["initial_replay_sha256"] == b["initial_replay_sha256"]
for key in ("actor", "noise_critic", "entropy_coefficient", "actor_optimizer", "noise_critic_optimizer", "entropy_optimizer"):
    assert a["unchanged"][key], key
for key in ("actor", "action_critic", "noise_critic"):
    assert not b["unchanged"][key], key
for arm in (a, b):
    assert arm["final_zip_corrupt_member"] is None
    for path in (out / arm["mode"] / "checkpoint").glob("*.zip"):
        with zipfile.ZipFile(path) as archive:
            assert archive.testzip() is None, path
summary = {
    "passed": True,
    "source_sha256": a["source_checkpoint_sha256"],
    "extra_transitions_per_arm": 20000,
    "extra_raw_environment_steps_per_arm": 80000,
    "extra_critic_updates_per_arm": a["extra_critic_gradient_updates"],
    "initial_replay_sha256_matched": True,
    "initial_replay_sha256": a["initial_replay_sha256"],
    "critic_only_unchanged": a["unchanged"],
    "joint_unchanged": b["unchanged"],
    "final_sha256": {arm["mode"]: arm["final_checkpoint_sha256"] for arm in (a, b)},
}
(out / "training_validation.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY
printf 'ALL FORMAL CONTINUATIONS COMPLETE at %s\n' "$(date -Is)"
