#!/usr/bin/env bash
# Read-only checkpoint evaluation for the three DSRL models; no training is performed.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HOME="$ROOT/.home"
export PATH="$ROOT/.venv/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:$ROOT/vendor/glew/usr/lib/x86_64-linux-gnu:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"
export D4RL_SUPPRESS_IMPORT_ERROR=1
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$ROOT/dsrl"

for seed in 1 2 3; do
  case "$seed" in
    1) run="$ROOT/runs/100k_seed1/gym-dsrl/dsrl_walker_100k_seed1/2026-12-17_11-57-12_1" ;;
    2) run="$ROOT/runs/100k_seed2/gym-dsrl/dsrl_walker_100k_seed2/2026-12-17_13-58-52_2" ;;
    3) run="$ROOT/runs/100k_seed3/gym-dsrl/dsrl_walker_100k_seed3/2026-12-17_14-06-58_3" ;;
  esac
  printf 'START candidate evaluation seed=%s at %s\n' "$seed" "$(date -Is)"
  "$ROOT/.venv/bin/python" evaluate_dsrl_candidates.py \
    --config "$run/.hydra/config.yaml" \
    --checkpoint "$run/checkpoint/final.zip" \
    --output "$ROOT/runs/candidate_eval_seed${seed}.json" \
    --episodes 20 \
    --methods stochastic_k1,deterministic_k1,stochastic_k4,stochastic_k8 \
    --env-seed-start 10000 \
    --policy-seed-start 20000 \
    > "$ROOT/runs/candidate_eval_seed${seed}.log" 2>&1
  printf 'DONE candidate evaluation seed=%s at %s\n' "$seed" "$(date -Is)"
done
printf 'ALL CANDIDATE EVALUATIONS COMPLETE\n'
