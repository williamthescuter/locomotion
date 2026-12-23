#!/usr/bin/env bash
# Diagnostic dose evaluation of frozen-actor critic-only checkpoints.
# The 0 and 20k points reuse the completed formal evaluation; do not select a
# checkpoint from these data and claim independent confirmation.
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
OUT="$FORMAL/checkpoint_evaluation"
if [[ -e "$OUT" ]]; then
  printf 'Refusing to reuse checkpoint evaluation directory: %s\n' "$OUT" >&2
  exit 1
fi
"$ROOT/.venv/bin/python" - "$FORMAL/training_validation.json" <<'PY'
import json
import sys
assert json.load(open(sys.argv[1]))["passed"] is True
PY
mkdir -p "$OUT"
CONFIG="$ROOT/runs/400k_seed1/config.yaml"
cd "$ROOT/dsrl"
for STEPS in 5000 10000 15000; do
  MODEL="critic_only_${STEPS}"
  CHECKPOINT="$FORMAL/critic_only/checkpoint/continuation_${STEPS}_steps.zip"
  test -f "$CHECKPOINT"
  printf 'START %s critic audit at %s\n' "$MODEL" "$(date -Is)"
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
printf 'ALL CHECKPOINT DOSE EVALUATIONS COMPLETE at %s\n' "$(date -Is)"
