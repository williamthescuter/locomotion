#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HOME="$ROOT/.home"
export PATH="$ROOT/.venv/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:$ROOT/vendor/glew/usr/lib/x86_64-linux-gnu:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"
export D4RL_SUPPRESS_IMPORT_ERROR=1
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

OUT="$ROOT/runs/risk_checkpoint_new_seed_confirmation"
PROTOCOL="$ROOT/risk_checkpoint_new_seed_protocol.json"
if [[ -e "$OUT" ]]; then
  printf 'Refusing to reuse new-seed confirmation output: %s\n' "$OUT" >&2
  exit 1
fi
"$ROOT/.venv/bin/python" - "$PROTOCOL" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
assert p["status"] == "fixed_before_any_new_seed_training_or_evaluation"
assert p["new_training_seeds"] == [5, 6, 7]
assert p["online_training"]["new_sb3_transitions"] == 80000
assert p["frozen_selector"]["total_validation_episodes"] == 1800
assert p["held_out_test"]["total_test_episodes_including_source_pairs"] == 1200
PY
mkdir -p "$OUT"
cp "$PROTOCOL" "$OUT/protocol.json"
printf 'NEW SEED CONFIRMATION START at %s\n' "$(date -Is)"

for SEED in 5 6 7; do
  SEED_OUT="$OUT/seed${SEED}"
  BASE="$SEED_OUT/base"
  CONT="$SEED_OUT/initial_replay_collection"
  NAME="dsrl_walker_400k_seed${SEED}"
  mkdir -p "$SEED_OUT"
  printf 'SEED %s BASE TRAINING START at %s\n' "$SEED" "$(date -Is)"
  "$ROOT/run_dsrl.sh" \
    seed="$SEED" \
    name="$NAME" \
    log_dir="$BASE" \
    +train.total_timesteps=92000 \
    +train.log_interval=1 \
    num_evals=20 \
    env.n_eval_envs=5 \
    save_model_interval=5000 \
    use_wandb=false \
    > "$SEED_OUT/base_training.log" 2>&1
  run_candidates=("$BASE"/gym-dsrl/"$NAME"/*_"$SEED")
  if [[ ! -d "${run_candidates[0]}" ]]; then
    printf 'Base output not found for seed %s\n' "$SEED" >&2
    exit 1
  fi
  RUN="${run_candidates[-1]}"
  printf '%s\n' "$RUN" > "$SEED_OUT/run_path.txt"
  "$ROOT/.venv/bin/python" "$ROOT/verify_pilot.py" "$RUN" > "$SEED_OUT/base_verification_stdout.json"
  cp "$RUN/pilot_verification.json" "$SEED_OUT/base_verification.json"
  cp "$RUN/.hydra/config.yaml" "$SEED_OUT/config.yaml"
  "$ROOT/.venv/bin/python" - "$SEED_OUT/base_verification.json" "$SEED" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
assert p["seed"] == int(sys.argv[2])
assert p["actual_summed_environment_transitions"] == 92000
assert p["raw_environment_steps_including_initial_collection"] == 400016
assert all(x["zip_corrupt_member"] is None for x in p["checkpoints"])
PY
  printf 'SEED %s BASE TRAINING DONE at %s\n' "$SEED" "$(date -Is)"

  mkdir -p "$CONT"
  CHECKPOINT="$RUN/checkpoint/final.zip"
  CONFIG="$RUN/.hydra/config.yaml"
  SHARED_REPLAY="$CONT/shared_initial_replay.npz"
  cd "$ROOT/dsrl"
  printf 'SEED %s INITIAL REPLAY COLLECTION START at %s\n' "$SEED" "$(date -Is)"
  "$ROOT/.venv/bin/python" train_dsrl_critic_continuation.py \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --output-dir "$CONT/critic_only" \
    --mode critic_only \
    --seed "$SEED" \
    --extra-timesteps 20000 \
    --init-rollout-steps 2001 \
    --save-freq 1250 \
    --replay-buffer-size 200000 \
    --initial-replay-out "$SHARED_REPLAY" \
    > "$CONT/critic_only.log" 2>&1
  "$ROOT/.venv/bin/python" - "$CONT/critic_only/continuation_manifest.json" "$SEED" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
assert p["seed"] == int(sys.argv[2])
assert p["initial_buffer_size"] == 2001
assert p["actual_extra_summed_transitions"] == 20000
assert p["extra_critic_gradient_updates"] == 50000
assert p["final_zip_corrupt_member"] is None
PY
  printf 'SEED %s INITIAL REPLAY READY at %s\n' "$SEED" "$(date -Is)"

  printf 'SEED %s ONLINE TRAINING START at %s\n' "$SEED" "$(date -Is)"
  "$ROOT/.venv/bin/python" train_dsrl_online_continuation.py \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --initial-replay "$SHARED_REPLAY" \
    --output-dir "$SEED_OUT/online" \
    --seed "$SEED" \
    --total-new-steps 80000 \
    --checkpoint-new-steps 40000 80000 \
    --log-every 4000 \
    > "$SEED_OUT/online_training.log" 2>&1
  "$ROOT/.venv/bin/python" - "$SEED_OUT/online/online_continuation_manifest.json" "$SEED" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
assert p["seed"] == int(sys.argv[2])
assert p["new_environment_transitions"] == p["new_replay_transitions"] == 80000
assert abs(p["actor_updates_added"] - 200000) <= 20
assert p["noise_critic_updates_added"] == 100000
assert set(p["checkpoints"]) == {"40000", "80000"}
assert all(x["zip_corrupt_member"] is None for x in p["checkpoints"].values())
PY
  printf 'SEED %s ONLINE TRAINING DONE at %s\n' "$SEED" "$(date -Is)"
done

for SEED in 5 6 7; do
  SEED_OUT="$OUT/seed${SEED}"
  RUN="$(cat "$SEED_OUT/run_path.txt")"
  CONFIG="$RUN/.hydra/config.yaml"
  SOURCE="$RUN/checkpoint/final.zip"
  mkdir -p "$SEED_OUT/validation"
  for MODEL in source_0 online_40k online_80k; do
    case "$MODEL" in
      source_0) CHECKPOINT="$SOURCE" ;;
      online_40k) CHECKPOINT="$SEED_OUT/online/online_40000.zip" ;;
      online_80k) CHECKPOINT="$SEED_OUT/online/online_80000.zip" ;;
    esac
    printf 'NEW SEED VALIDATION %s %s START at %s\n' "$SEED" "$MODEL" "$(date -Is)"
    cd "$ROOT/dsrl"
    "$ROOT/.venv/bin/python" evaluate_dsrl_candidates.py \
      --config "$CONFIG" \
      --checkpoint "$CHECKPOINT" \
      --output "$SEED_OUT/validation/${MODEL}_policy.json" \
      --episodes 200 \
      --methods stochastic_k1 \
      --env-seed-start 123000 \
      --policy-seed-start 124000 \
      > "$SEED_OUT/validation/${MODEL}_policy.log" 2>&1
    printf 'NEW SEED VALIDATION %s %s DONE at %s\n' "$SEED" "$MODEL" "$(date -Is)"
  done
done

cd "$ROOT"
"$ROOT/.venv/bin/python" runs/select_risk_checkpoint_new_seeds.py | tee "$OUT/selection.log"

for SEED in 5 6 7; do
  SEED_OUT="$OUT/seed${SEED}"
  RUN="$(cat "$SEED_OUT/run_path.txt")"
  CONFIG="$RUN/.hydra/config.yaml"
  SOURCE="$RUN/checkpoint/final.zip"
  SELECTED="$("$ROOT/.venv/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]["selected_model"])' "$OUT/selection.json" "$SEED")"
  mkdir -p "$SEED_OUT/test"
  for MODEL in source_0 selected; do
    if [[ "$MODEL" == "source_0" ]]; then
      CHECKPOINT="$SOURCE"
    else
      case "$SELECTED" in
        source_0) CHECKPOINT="$SOURCE" ;;
        online_40k) CHECKPOINT="$SEED_OUT/online/online_40000.zip" ;;
        online_80k) CHECKPOINT="$SEED_OUT/online/online_80000.zip" ;;
        *) printf 'Unknown selected model: %s\n' "$SELECTED" >&2; exit 1 ;;
      esac
    fi
    printf 'NEW SEED TEST %s %s (%s) START at %s\n' "$SEED" "$MODEL" "$SELECTED" "$(date -Is)"
    cd "$ROOT/dsrl"
    "$ROOT/.venv/bin/python" evaluate_dsrl_candidates.py \
      --config "$CONFIG" \
      --checkpoint "$CHECKPOINT" \
      --output "$SEED_OUT/test/${MODEL}_policy.json" \
      --episodes 200 \
      --methods stochastic_k1 \
      --env-seed-start 133000 \
      --policy-seed-start 134000 \
      > "$SEED_OUT/test/${MODEL}_policy.log" 2>&1
    printf 'NEW SEED TEST %s %s DONE at %s\n' "$SEED" "$MODEL" "$(date -Is)"
  done
done
cd "$ROOT"
"$ROOT/.venv/bin/python" runs/analyze_risk_checkpoint_new_seeds.py
printf 'NEW SEED RISK CONFIRMATION ALL STAGES COMPLETE at %s\n' "$(date -Is)"
