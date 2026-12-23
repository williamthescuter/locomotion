#!/usr/bin/env bash
# Larger paired policy confirmation on fresh seeds for both seed-1 dose checkpoints.
# Evaluation only: no training state or checkpoint is modified.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HOME="$ROOT/.home"
export PATH="$ROOT/.venv/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:$ROOT/vendor/glew/usr/lib/x86_64-linux-gnu:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"
export D4RL_SUPPRESS_IMPORT_ERROR=1
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

ORIGINAL_CANDIDATES=("$ROOT"/runs/100k_seed1/gym-dsrl/dsrl_walker_100k_seed1/*_1)
ORIGINAL_RUN="${ORIGINAL_CANDIDATES[0]}"
EXTENDED_RUN="$(cat "$ROOT/runs/400k_seed1/run_path.txt")"
OUT="$ROOT/runs/policy_confirmation_100"
mkdir -p "$OUT"

for dose in 100k 400k; do
  if [[ "$dose" == 100k ]]; then
    RUN="$ORIGINAL_RUN"
  else
    RUN="$EXTENDED_RUN"
  fi
  OUTPUT="$OUT/${dose}_seed1.json"
  if [[ -e "$OUTPUT" ]]; then
    printf 'Refusing to overwrite existing evaluation: %s\n' "$OUTPUT" >&2
    exit 1
  fi
  printf 'START 100-episode policy confirmation dose=%s at %s\n' "$dose" "$(date -Is)"
  cd "$ROOT/dsrl"
  "$ROOT/.venv/bin/python" "$ROOT/evaluate_dsrl_candidates.py" \
    --config "$RUN/.hydra/config.yaml" \
    --checkpoint "$RUN/checkpoint/final.zip" \
    --output "$OUTPUT" \
    --episodes 100 \
    --methods stochastic_k1,stochastic_k4 \
    --env-seed-start 14000 \
    --policy-seed-start 26000 \
    > "$OUT/${dose}_seed1.log" 2>&1
done
printf 'POLICY CONFIRMATION COMPLETE at %s\n' "$(date -Is)"
