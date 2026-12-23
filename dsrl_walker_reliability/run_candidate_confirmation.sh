#!/usr/bin/env bash
# Fresh-seed confirmation for one intervention selected on the development set.
set -euo pipefail
if [[ $# -ne 1 ]]; then
  echo "Usage: bash run_candidate_confirmation.sh {deterministic_k1|stochastic_k4|stochastic_k8}" >&2
  exit 2
fi
METHOD="$1"
case "$METHOD" in
  deterministic_k1|stochastic_k4|stochastic_k8) ;;
  *) echo "Unsupported method: $METHOD" >&2; exit 2 ;;
esac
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
  printf 'START fresh confirmation seed=%s method=%s at %s\n' "$seed" "$METHOD" "$(date -Is)"
  "$ROOT/.venv/bin/python" evaluate_dsrl_candidates.py \
    --config "$run/.hydra/config.yaml" \
    --checkpoint "$run/checkpoint/final.zip" \
    --output "$ROOT/runs/candidate_confirm_${METHOD}_seed${seed}.json" \
    --episodes 20 \
    --methods "stochastic_k1,${METHOD}" \
    --env-seed-start 11000 \
    --policy-seed-start 21000 \
    > "$ROOT/runs/candidate_confirm_${METHOD}_seed${seed}.log" 2>&1
  printf 'DONE fresh confirmation seed=%s method=%s at %s\n' "$seed" "$METHOD" "$(date -Is)"
done
printf 'ALL FRESH CONFIRMATION EVALUATIONS COMPLETE\n'
