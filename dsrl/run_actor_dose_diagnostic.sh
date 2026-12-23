#!/usr/bin/env bash
# Preregistered no-training diagnostic of actor dose, critic alignment, and action drift.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HOME="$ROOT/.home"
export PATH="$ROOT/.venv/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:$ROOT/vendor/glew/usr/lib/x86_64-linux-gnu:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"
export D4RL_SUPPRESS_IMPORT_ERROR=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT/dsrl:${PYTHONPATH:-}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8

MODE="${1:-full}"
if [[ "$MODE" != "smoke" && "$MODE" != "full" ]]; then
  printf 'Usage: %s [smoke|full]\n' "$0" >&2
  exit 2
fi
if [[ "$MODE" == "smoke" ]]; then
  OUT="$ROOT/runs/actor_dose_diagnostic_smoke"
  SEEDS=(2)
  MODELS=(source_0)
  STATES=1
else
  OUT="$ROOT/runs/actor_dose_diagnostic"
  SEEDS=(2 3 4)
  MODELS=(source_0 actor_50k actor_200k)
  STATES=32
fi
PROTOCOL="$ROOT/actor_dose_diagnostic_protocol.json"
if [[ -e "$OUT" ]]; then
  printf 'Refusing to reuse diagnostic output directory: %s\n' "$OUT" >&2
  exit 1
fi
"$ROOT/.venv/bin/python" - "$PROTOCOL" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
assert p["status"] == "fixed_before_evaluation"
assert p["independent_training_seeds"] == [2, 3, 4]
assert p["fresh_evaluation"]["states_per_model"] == 32
assert p["fresh_evaluation"]["candidate_rollouts_total"] == 4608
assert p["controls"]["new_model_training"] is False
assert p["controls"]["modify_existing_checkpoints"] is False
PY
mkdir -p "$OUT"
cp "$PROTOCOL" "$OUT/protocol.json"
printf '{"mode":"%s","states_per_model":%s,"started_at":"%s"}\n' "$MODE" "$STATES" "$(date -Is)" > "$OUT/execution.json"
printf 'ACTOR DOSE DIAGNOSTIC %s START at %s\n' "$MODE" "$(date -Is)"

for SEED in "${SEEDS[@]}"; do
  SOURCE_ROOT="$ROOT/runs/critic_continuation_multiseed/seed${SEED}"
  TRAIN_OUT="$ROOT/runs/actor_dose_multiseed/seed${SEED}/training"
  RUN="$(cat "$SOURCE_ROOT/run_path.txt")"
  CONFIG="$RUN/.hydra/config.yaml"
  SOURCE_CHECKPOINT="$RUN/checkpoint/final.zip"
  test -f "$CONFIG"
  test -f "$SOURCE_CHECKPOINT"
  test -f "$TRAIN_OUT/actor_dose_manifest.json"
  mkdir -p "$OUT/seed${SEED}"
  for MODEL in "${MODELS[@]}"; do
    case "$MODEL" in
      source_0) CHECKPOINT="$SOURCE_CHECKPOINT" ;;
      actor_50k) CHECKPOINT="$TRAIN_OUT/actor_50000.zip" ;;
      actor_200k) CHECKPOINT="$TRAIN_OUT/actor_200000.zip" ;;
    esac
    test -f "$CHECKPOINT"
    printf 'SEED %s %s DIAGNOSTIC START at %s\n' "$SEED" "$MODEL" "$(date -Is)"
    (
      cd "$ROOT/dsrl"
      "$ROOT/.venv/bin/python" "$ROOT/audit_actor_dose_diagnostic.py" \
        --config "$CONFIG" \
        --checkpoint "$CHECKPOINT" \
        --output "$OUT/seed${SEED}/${MODEL}.json" \
        --states "$STATES" \
        --candidates 4 \
        --followups 4 \
        --env-seed-start 70000 \
        --candidate-policy-seed-start 71000 \
        --followup-policy-seed-start 72000 \
        --save-candidates
    ) > "$OUT/seed${SEED}/${MODEL}.log" 2>&1
    printf 'SEED %s %s DIAGNOSTIC DONE at %s\n' "$SEED" "$MODEL" "$(date -Is)"
  done
  "$ROOT/.venv/bin/python" - "$OUT/seed${SEED}" "$TRAIN_OUT/actor_dose_manifest.json" "$SEED" "$STATES" "${MODELS[@]}" <<'PY'
import json
from pathlib import Path
import sys
out = Path(sys.argv[1])
manifest = json.loads(Path(sys.argv[2]).read_text())
seed = int(sys.argv[3])
states = int(sys.argv[4])
models = sys.argv[5:]
expected = {
    "source_0": manifest["source_checkpoint_sha256"],
    "actor_50k": manifest["checkpoints"]["50000"]["sha256"],
    "actor_200k": manifest["checkpoints"]["200000"]["sha256"],
}
validation = {"passed": True, "seed": seed, "states_per_model": states, "models": {}}
for model in models:
    d = json.loads((out / f"{model}.json").read_text())
    assert d["checkpoint_sha256"] == expected[model]
    assert d["states_completed"] == states
    assert len(d["states_data"]) == states
    assert d["summary"]["candidate_rollouts"] == states * 16
    assert all("candidate_action_chunks" in row for row in d["states_data"])
    assert all(row["env_seed"] == 70000 + row["state_index"] for row in d["states_data"])
    assert all(row["candidate_policy_seed"] == 71000 + row["state_index"] for row in d["states_data"])
    validation["models"][model] = {
        "checkpoint_sha256": d["checkpoint_sha256"],
        "candidate_rollouts": d["summary"]["candidate_rollouts"],
        "elapsed_seconds": d["elapsed_seconds"],
    }
(out / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
PY
done
printf 'ACTOR DOSE DIAGNOSTIC %s COMPLETE at %s\n' "$MODE" "$(date -Is)"
if [[ "$MODE" == "full" ]]; then
  "$ROOT/.venv/bin/python" "$ROOT/analyze_actor_dose_diagnostic.py" --input "$OUT" --output "$OUT/analysis"
fi
