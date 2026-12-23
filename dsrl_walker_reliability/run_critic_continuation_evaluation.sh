#!/usr/bin/env bash
# Fresh-seed evaluation of source, critic-only and joint continuations.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HOME="$ROOT/.home"
export PATH="$ROOT/.venv/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:$ROOT/vendor/glew/usr/lib/x86_64-linux-gnu:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"
export D4RL_SUPPRESS_IMPORT_ERROR=1
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

FORMAL="$ROOT/runs/critic_continuation_20k"
OUT="$FORMAL/evaluation"
if [[ -e "$OUT" ]]; then
  printf 'Refusing to reuse evaluation directory: %s\n' "$OUT" >&2
  exit 1
fi
"$ROOT/.venv/bin/python" - "$FORMAL/training_validation.json" <<'PY'
import json
import sys
assert json.load(open(sys.argv[1]))["passed"] is True
PY
mkdir -p "$OUT"
RUN="$(cat "$ROOT/runs/400k_seed1/run_path.txt")"
CONFIG="$ROOT/runs/400k_seed1/config.yaml"
SOURCE="$RUN/checkpoint/final.zip"
cd "$ROOT/dsrl"
for MODEL in source_400k critic_only joint; do
  case "$MODEL" in
    source_400k) CHECKPOINT="$SOURCE" ;;
    critic_only) CHECKPOINT="$FORMAL/critic_only/checkpoint/final.zip" ;;
    joint) CHECKPOINT="$FORMAL/joint/checkpoint/final.zip" ;;
  esac
  printf 'START %s fresh critic audit at %s\n' "$MODEL" "$(date -Is)"
  "$ROOT/.venv/bin/python" audit_critic_ranking.py \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --output "$OUT/${MODEL}_critic_audit.json" \
    --states 32 \
    --candidates 4 \
    --followups 4 \
    --env-seed-start 16000 \
    --candidate-policy-seed-start 29000 \
    --followup-policy-seed-start 30000 \
    > "$OUT/${MODEL}_critic_audit.log" 2>&1
  printf 'START %s 100-episode paired evaluation at %s\n' "$MODEL" "$(date -Is)"
  "$ROOT/.venv/bin/python" evaluate_dsrl_candidates.py \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --output "$OUT/${MODEL}_policy.json" \
    --episodes 100 \
    --methods stochastic_k1,stochastic_k4 \
    --env-seed-start 17000 \
    --policy-seed-start 31000 \
    > "$OUT/${MODEL}_policy.log" 2>&1
  printf 'DONE %s evaluation at %s\n' "$MODEL" "$(date -Is)"
done
printf 'ALL CONTINUATION EVALUATIONS COMPLETE at %s\n' "$(date -Is)"
