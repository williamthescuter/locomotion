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

OUT="$ROOT/runs/risk_checkpoint_selection_exploratory"
if [[ -e "$OUT" ]]; then
  printf 'Refusing to reuse risk-selection output: %s\n' "$OUT" >&2
  exit 1
fi
mkdir -p "$OUT"
cp "$ROOT/risk_checkpoint_selection_protocol.json" "$OUT/protocol.json"

for SEED in 2 3 4; do
  SOURCE_ROOT="$ROOT/runs/critic_continuation_multiseed/seed${SEED}"
  RUN="$(cat "$SOURCE_ROOT/run_path.txt")"
  CONFIG="$RUN/.hydra/config.yaml"
  SOURCE="$RUN/checkpoint/final.zip"
  if [[ "$SEED" -eq 2 ]]; then
    ONLINE_ROOT="$ROOT/runs/online_continuation_pilot/seed${SEED}/training"
  else
    ONLINE_ROOT="$ROOT/runs/online_continuation_confirmation/seed${SEED}/training"
  fi
  mkdir -p "$OUT/seed${SEED}/validation"
  for MODEL in source_0 online_40k online_80k; do
    case "$MODEL" in
      source_0) CHECKPOINT="$SOURCE" ;;
      online_40k) CHECKPOINT="$ONLINE_ROOT/online_40000.zip" ;;
      online_80k) CHECKPOINT="$ONLINE_ROOT/online_80000.zip" ;;
    esac
    test -f "$CHECKPOINT"
    printf 'RISK VALIDATION SEED %s %s START at %s\n' "$SEED" "$MODEL" "$(date -Is)"
    cd "$ROOT/dsrl"
    "$ROOT/.venv/bin/python" evaluate_dsrl_candidates.py \
      --config "$CONFIG" \
      --checkpoint "$CHECKPOINT" \
      --output "$OUT/seed${SEED}/validation/${MODEL}_policy.json" \
      --episodes 200 \
      --methods stochastic_k1 \
      --env-seed-start 103000 \
      --policy-seed-start 104000 \
      > "$OUT/seed${SEED}/validation/${MODEL}_policy.log" 2>&1
    printf 'RISK VALIDATION SEED %s %s DONE at %s\n' "$SEED" "$MODEL" "$(date -Is)"
  done
done

cd "$ROOT"
"$ROOT/.venv/bin/python" runs/select_risk_checkpoint.py | tee "$OUT/selection.log"

for SEED in 2 3 4; do
  SOURCE_ROOT="$ROOT/runs/critic_continuation_multiseed/seed${SEED}"
  RUN="$(cat "$SOURCE_ROOT/run_path.txt")"
  CONFIG="$RUN/.hydra/config.yaml"
  SOURCE="$RUN/checkpoint/final.zip"
  if [[ "$SEED" -eq 2 ]]; then
    ONLINE_ROOT="$ROOT/runs/online_continuation_pilot/seed${SEED}/training"
  else
    ONLINE_ROOT="$ROOT/runs/online_continuation_confirmation/seed${SEED}/training"
  fi
  SELECTED="$("$ROOT/.venv/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]["selected_model"])' "$OUT/selection.json" "$SEED")"
  mkdir -p "$OUT/seed${SEED}/test"
  for MODEL in source_0 selected; do
    if [[ "$MODEL" == "source_0" ]]; then
      CHECKPOINT="$SOURCE"
    else
      case "$SELECTED" in
        source_0) CHECKPOINT="$SOURCE" ;;
        online_40k) CHECKPOINT="$ONLINE_ROOT/online_40000.zip" ;;
        online_80k) CHECKPOINT="$ONLINE_ROOT/online_80000.zip" ;;
        *) printf 'Unknown selected model: %s\n' "$SELECTED" >&2; exit 1 ;;
      esac
    fi
    printf 'RISK TEST SEED %s %s (%s) START at %s\n' "$SEED" "$MODEL" "$SELECTED" "$(date -Is)"
    cd "$ROOT/dsrl"
    "$ROOT/.venv/bin/python" evaluate_dsrl_candidates.py \
      --config "$CONFIG" \
      --checkpoint "$CHECKPOINT" \
      --output "$OUT/seed${SEED}/test/${MODEL}_policy.json" \
      --episodes 200 \
      --methods stochastic_k1 \
      --env-seed-start 113000 \
      --policy-seed-start 114000 \
      > "$OUT/seed${SEED}/test/${MODEL}_policy.log" 2>&1
    printf 'RISK TEST SEED %s %s DONE at %s\n' "$SEED" "$MODEL" "$(date -Is)"
  done
done
printf 'RISK CHECKPOINT SELECTION ALL STAGES COMPLETE at %s\n' "$(date -Is)"
