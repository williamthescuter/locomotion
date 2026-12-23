#!/usr/bin/env bash
# Fresh-state, paired-rollout critic audit; no training or checkpoint writes.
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
  printf 'START critic audit seed=%s at %s\n' "$seed" "$(date -Is)"
  "$ROOT/.venv/bin/python" audit_critic_ranking.py \
    --config "$run/.hydra/config.yaml" \
    --checkpoint "$run/checkpoint/final.zip" \
    --output "$ROOT/runs/critic_audit_seed${seed}.json" \
    --states 16 \
    --candidates 4 \
    --followups 2 \
    --env-seed-start 12000 \
    --candidate-policy-seed-start 22000 \
    --followup-policy-seed-start 23000 \
    > "$ROOT/runs/critic_audit_seed${seed}.log" 2>&1
  printf 'DONE critic audit seed=%s at %s\n' "$seed" "$(date -Is)"
done
printf 'ALL CRITIC AUDITS COMPLETE\n'
