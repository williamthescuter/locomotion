#!/usr/bin/env bash
# Paired fresh-state critic audit for the original and extended seed-1 models.
# Evaluation only: neither checkpoint nor any training process is modified.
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
EXTENDED_RUN="$(cat "$ROOT/runs/400k_seed1/run_path.txt")"
ORIGINAL_RUN="${ORIGINAL_CANDIDATES[0]}"
OUT="$ROOT/runs/fresh_critic_confirmation"
mkdir -p "$OUT"

for dose in 100k 400k; do
  if [[ "$dose" == 100k ]]; then
    RUN="$ORIGINAL_RUN"
  else
    RUN="$EXTENDED_RUN"
  fi
  OUTPUT="$OUT/${dose}_seed1.json"
  if [[ -e "$OUTPUT" ]]; then
    printf 'Refusing to overwrite existing audit: %s\n' "$OUTPUT" >&2
    exit 1
  fi
  printf 'START fresh critic confirmation dose=%s at %s\n' "$dose" "$(date -Is)"
  cd "$ROOT/dsrl"
  "$ROOT/.venv/bin/python" "$ROOT/audit_critic_ranking.py" \
    --config "$RUN/.hydra/config.yaml" \
    --checkpoint "$RUN/checkpoint/final.zip" \
    --output "$OUTPUT" \
    --states 32 \
    --candidates 4 \
    --followups 4 \
    --env-seed-start 13000 \
    --candidate-policy-seed-start 24000 \
    --followup-policy-seed-start 25000 \
    --save-candidates \
    > "$OUT/${dose}_seed1.log" 2>&1
done
printf 'FRESH CRITIC CONFIRMATION COMPLETE at %s\n' "$(date -Is)"
