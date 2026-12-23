#!/usr/bin/env bash
# Frozen conservative-score confirmation for the 400k seed-1 model.
# Uses the same disjoint seed pairs as the original 100k three-method test.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HOME="$ROOT/.home"
export PATH="$ROOT/.venv/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:$ROOT/vendor/glew/usr/lib/x86_64-linux-gnu:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"
export D4RL_SUPPRESS_IMPORT_ERROR=1
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

RUN="$(cat "$ROOT/runs/400k_seed1/run_path.txt")"
OUT="$ROOT/runs/conservative_policy_confirmation_100"
mkdir -p "$OUT"
test ! -e "$OUT/400k_seed1.json"
printf 'START 400k conservative policy confirmation at %s\n' "$(date -Is)"
cd "$ROOT/dsrl"
"$ROOT/.venv/bin/python" "$ROOT/dsrl/evaluate_dsrl_conservative.py" \
  --config "$RUN/.hydra/config.yaml" \
  --checkpoint "$RUN/checkpoint/final.zip" \
  --output "$OUT/400k_seed1.json" \
  --episodes 100 \
  --methods stochastic_k1,stochastic_k4,stochastic_k4_conservative_0p5 \
  --env-seed-start 15100 \
  --policy-seed-start 28100 \
  > "$OUT/400k_seed1.log" 2>&1
printf 'ALL 400k CONSERVATIVE POLICY CONFIRMATIONS COMPLETE at %s\n' "$(date -Is)"
