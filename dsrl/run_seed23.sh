#!/usr/bin/env bash
# Sequential DSRL seed 2/3 training and fixed evaluation in this project only.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HOME="$ROOT/.home"
export PATH="$ROOT/.venv/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:$ROOT/vendor/glew/usr/lib/x86_64-linux-gnu:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"
export D4RL_SUPPRESS_IMPORT_ERROR=1
export PYTHONUNBUFFERED=1

df -h "$ROOT"

run_seed() {
  local seed="$1"
  local name="dsrl_walker_100k_seed${seed}"
  local logdir="$ROOT/runs/100k_seed${seed}"

  if [[ -e "$logdir" ]]; then
    printf 'Refusing to reuse existing run directory: %s\n' "$logdir" >&2
    return 1
  fi

  printf 'START training seed=%s at %s\n' "$seed" "$(date -Is)"
  "$ROOT/run_dsrl.sh" \
    seed="$seed" \
    name="$name" \
    log_dir="$logdir" \
    +train.total_timesteps=17000 \
    +train.log_interval=1 \
    use_wandb=false \
    > "$ROOT/runs_100k_seed${seed}.log" 2>&1

  local run_candidates=("$logdir"/gym-dsrl/"$name"/*_"$seed")
  if [[ ! -d "${run_candidates[0]}" ]]; then
    printf 'Training output directory not found for seed=%s\n' "$seed" >&2
    return 1
  fi
  local run="${run_candidates[-1]}"

  printf 'START verification seed=%s run=%s\n' "$seed" "$run"
  "$ROOT/.venv/bin/python" "$ROOT/verify_pilot.py" "$run" \
    > "$logdir/pilot_verification_stdout.json"

  printf 'START fixed evaluation seed=%s at %s\n' "$seed" "$(date -Is)"
  cd "$ROOT/dsrl"
  "$ROOT/.venv/bin/python" evaluate_dsrl_fixed.py \
    --config "$run/.hydra/config.yaml" \
    --checkpoint "$run/checkpoint/final.zip" \
    --output "$logdir/fixed_eval_20.json" \
    --episodes 20 \
    --env-seed-start 10000 \
    --policy-seed-start 20000 \
    > "$ROOT/runs/100k_seed${seed}_fixed_eval.log" 2>&1

  printf 'DONE seed=%s at %s\n' "$seed" "$(date -Is)"
}

run_seed 2
run_seed 3
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader
printf 'ALL SEED 2/3 TRAINING AND EVALUATION COMPLETE\n'
