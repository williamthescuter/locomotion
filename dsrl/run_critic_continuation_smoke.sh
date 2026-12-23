#!/usr/bin/env bash
# Smoke-test both continuation modes without touching existing runs.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HOME="$ROOT/.home"
export PATH="$ROOT/.venv/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:$ROOT/vendor/glew/usr/lib/x86_64-linux-gnu:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"
export D4RL_SUPPRESS_IMPORT_ERROR=1
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

OUT="$ROOT/runs/critic_continuation_smoke_004"
if [[ -e "$OUT" ]]; then
  printf 'Refusing to reuse smoke directory: %s\n' "$OUT" >&2
  exit 1
fi
mkdir -p "$OUT"
RUN="$(cat "$ROOT/runs/400k_seed1/run_path.txt")"
CONFIG="$ROOT/runs/400k_seed1/config.yaml"
CHECKPOINT="$RUN/checkpoint/final.zip"
SHARED_REPLAY="$OUT/shared_initial_replay.npz"
cd "$ROOT/dsrl"
for MODE in critic_only joint; do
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
    --extra-timesteps 16 \
    --init-rollout-steps 8 \
    --save-freq 100000 \
    --replay-buffer-size 1000 \
    "${REPLAY_ARGS[@]}" \
    > "$OUT/${MODE}.log" 2>&1
done
"$ROOT/.venv/bin/python" - "$OUT" <<'PY'
import json
from pathlib import Path
import sys
out = Path(sys.argv[1])
a = json.loads((out / "critic_only" / "continuation_manifest.json").read_text())
b = json.loads((out / "joint" / "continuation_manifest.json").read_text())
assert a["source_checkpoint_sha256"] == b["source_checkpoint_sha256"]
assert a["actual_extra_summed_transitions"] == b["actual_extra_summed_transitions"] == 16
assert a["extra_critic_gradient_updates"] == b["extra_critic_gradient_updates"]
assert a["initial_buffer_size"] == b["initial_buffer_size"] == 8
assert a["initial_replay_sha256"] == b["initial_replay_sha256"]
for key in ("actor", "noise_critic", "entropy_coefficient", "actor_optimizer", "noise_critic_optimizer", "entropy_optimizer"):
    assert a["unchanged"][key], key
for key in ("actor", "action_critic", "noise_critic"):
    assert not b["unchanged"][key], key
summary = {
    "passed": True,
    "source_sha256": a["source_checkpoint_sha256"],
    "extra_transitions_per_arm": 16,
    "extra_critic_updates_per_arm": a["extra_critic_gradient_updates"],
    "critic_only_unchanged": a["unchanged"],
    "joint_unchanged": b["unchanged"],
}
(out / "smoke_validation.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY
