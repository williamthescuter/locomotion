#!/usr/bin/env bash
# Independent 400k-raw-step training-dose control for seed 1.
# Never reuses or modifies the original 100k checkpoints.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HOME="$ROOT/.home"
export PATH="$ROOT/.venv/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:$ROOT/vendor/glew/usr/lib/x86_64-linux-gnu:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"
export D4RL_SUPPRESS_IMPORT_ERROR=1
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

NAME="dsrl_walker_400k_seed1"
LOGDIR="$ROOT/runs/400k_seed1"
if [[ -e "$LOGDIR" ]]; then
  printf 'Refusing to reuse existing run directory: %s\n' "$LOGDIR" >&2
  exit 1
fi
mkdir -p "$LOGDIR"
printf 'START extended training seed=1 at %s\n' "$(date -Is)"
"$ROOT/run_dsrl.sh" \
  seed=1 \
  name="$NAME" \
  log_dir="$LOGDIR" \
  +train.total_timesteps=92000 \
  +train.log_interval=1 \
  num_evals=20 \
  env.n_eval_envs=5 \
  save_model_interval=5000 \
  use_wandb=false \
  > "$ROOT/runs_400k_seed1.log" 2>&1

run_candidates=("$LOGDIR"/gym-dsrl/"$NAME"/*_1)
if [[ ! -d "${run_candidates[0]}" ]]; then
  echo 'Extended training output directory not found' >&2
  exit 1
fi
RUN="${run_candidates[-1]}"
printf '%s\n' "$RUN" > "$LOGDIR/run_path.txt"
printf 'START checkpoint verification at %s\n' "$(date -Is)"
"$ROOT/.venv/bin/python" "$ROOT/verify_pilot.py" "$RUN" > "$LOGDIR/pilot_verification_stdout.json"
cp "$RUN/pilot_verification.json" "$LOGDIR/pilot_verification.json"
cp "$RUN/.hydra/config.yaml" "$LOGDIR/config.yaml"

cd "$ROOT/dsrl"
for split in dev fresh; do
  if [[ "$split" == dev ]]; then
    ENV_START=10000
    POLICY_START=20000
  else
    ENV_START=11000
    POLICY_START=21000
  fi
  printf 'START extended %s paired evaluation at %s\n' "$split" "$(date -Is)"
  "$ROOT/.venv/bin/python" evaluate_dsrl_candidates.py \
    --config "$RUN/.hydra/config.yaml" \
    --checkpoint "$RUN/checkpoint/final.zip" \
    --output "$LOGDIR/paired_${split}.json" \
    --episodes 20 \
    --methods stochastic_k1,stochastic_k4 \
    --env-seed-start "$ENV_START" \
    --policy-seed-start "$POLICY_START" \
    > "$LOGDIR/paired_${split}.log" 2>&1
done

printf 'START identical-state critic audit at %s\n' "$(date -Is)"
"$ROOT/.venv/bin/python" audit_critic_ranking.py \
  --config "$RUN/.hydra/config.yaml" \
  --checkpoint "$RUN/checkpoint/final.zip" \
  --output "$LOGDIR/critic_audit.json" \
  --states 16 \
  --candidates 4 \
  --followups 2 \
  --env-seed-start 12000 \
  --candidate-policy-seed-start 22000 \
  --followup-policy-seed-start 23000 \
  > "$LOGDIR/critic_audit.log" 2>&1
printf 'ALL EXTENDED TRAINING AND AUDITS COMPLETE at %s\n' "$(date -Is)"
