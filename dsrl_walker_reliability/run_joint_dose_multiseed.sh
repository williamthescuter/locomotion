#!/usr/bin/env bash
# Preregistered fixed-replay official joint DSRL dose control.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HOME="$ROOT/.home"
export PATH="$ROOT/.venv/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:$ROOT/vendor/glew/usr/lib/x86_64-linux-gnu:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"
export D4RL_SUPPRESS_IMPORT_ERROR=1
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

OUT="$ROOT/runs/joint_dose_multiseed"
PROTOCOL="$ROOT/joint_dose_protocol.json"
if [[ -e "$OUT" ]]; then
  printf 'Refusing to reuse joint-dose output directory: %s\n' "$OUT" >&2
  exit 1
fi
"$ROOT/.venv/bin/python" - "$PROTOCOL" <<'PY'
import json
import sys
p = json.load(open(sys.argv[1]))
assert p["status"] == "fixed_before_training"
assert p["independent_training_seeds"] == [2, 3, 4]
assert p["joint_optimization"]["doses"] == [0, 50000, 200000]
assert p["joint_optimization"]["new_environment_interactions"] == 0
assert p["evaluation"]["full_episodes"]["new_full_episodes"] == 1200
PY
mkdir -p "$OUT"
cp "$PROTOCOL" "$OUT/protocol.json"
printf 'JOINT DOSE START at %s\n' "$(date -Is)"

for SEED in 2 3 4; do
  SOURCE_ROOT="$ROOT/runs/critic_continuation_multiseed/seed${SEED}"
  SEED_OUT="$OUT/seed${SEED}"
  TRAIN_OUT="$SEED_OUT/training"
  EVAL_OUT="$SEED_OUT/evaluation"
  RUN="$(cat "$SOURCE_ROOT/run_path.txt")"
  CHECKPOINT="$RUN/checkpoint/final.zip"
  CONFIG="$RUN/.hydra/config.yaml"
  REPLAY="$SOURCE_ROOT/continuation/shared_initial_replay.npz"
  for REQUIRED in "$CHECKPOINT" "$CONFIG" "$REPLAY"; do
    if [[ ! -f "$REQUIRED" ]]; then
      printf 'Missing required source file: %s\n' "$REQUIRED" >&2
      exit 1
    fi
  done
  mkdir -p "$EVAL_OUT"
  printf 'SEED %s JOINT TRAINING START at %s\n' "$SEED" "$(date -Is)"
  cd "$ROOT/dsrl"
  "$ROOT/.venv/bin/python" train_dsrl_joint_dose.py \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --initial-replay "$REPLAY" \
    --output-dir "$TRAIN_OUT" \
    --seed "$SEED" \
    --doses 50000 200000 \
    --log-every 1000 \
    > "$SEED_OUT/joint_training.log" 2>&1
  printf 'SEED %s JOINT TRAINING DONE at %s\n' "$SEED" "$(date -Is)"

  "$ROOT/.venv/bin/python" - "$TRAIN_OUT" "$SEED" <<'PY'
import json
from pathlib import Path
import sys
p = Path(sys.argv[1])
seed = int(sys.argv[2])
d = json.loads((p / "joint_dose_manifest.json").read_text())
assert d["seed"] == seed
assert d["actor_doses"] == [0, 50000, 200000]
assert d["actor_updates_completed"] == 200000
assert d["official_action_critic_updates_added"] == 200000
assert d["noise_critic_updates_added"] == 100000
assert d["new_environment_interactions"] == 0
assert d["replay_unchanged"] is True
assert d["frozen"] == ["replay_buffer"]
for key in d["updated"]:
    assert not d["unchanged"][key], key
for checkpoint in d["checkpoints"].values():
    assert checkpoint["zip_corrupt_member"] is None
(p / "training_validation.json").write_text(json.dumps({
    "passed": True,
    "seed": seed,
    "source_sha256": d["source_checkpoint_sha256"],
    "replay_sha256": d["initial_replay_file_sha256"],
    "checkpoint_sha256": {k: v["sha256"] for k, v in d["checkpoints"].items()},
    "updated": d["updated"],
    "actor_updates": d["actor_doses"],
    "noise_critic_updates_added": d["noise_critic_updates_added"],
    "new_environment_interactions": 0,
}, indent=2) + "\n")
PY

  for MODEL in joint_50k joint_200k; do
    case "$MODEL" in
      joint_50k) EVAL_CHECKPOINT="$TRAIN_OUT/joint_50000.zip" ;;
      joint_200k) EVAL_CHECKPOINT="$TRAIN_OUT/joint_200000.zip" ;;
    esac
    printf 'SEED %s %s EVALUATION START at %s\n' "$SEED" "$MODEL" "$(date -Is)"
    "$ROOT/.venv/bin/python" evaluate_dsrl_candidates.py \
      --config "$CONFIG" \
      --checkpoint "$EVAL_CHECKPOINT" \
      --output "$EVAL_OUT/${MODEL}_policy.json" \
      --episodes 100 \
      --methods stochastic_k1,stochastic_k4 \
      --env-seed-start 53000 \
      --policy-seed-start 64000 \
      > "$EVAL_OUT/${MODEL}_policy.log" 2>&1
    printf 'SEED %s %s EVALUATION DONE at %s\n' "$SEED" "$MODEL" "$(date -Is)"
  done

  "$ROOT/.venv/bin/python" - "$SEED_OUT" "$SEED" <<'PY'
import json
from pathlib import Path
import sys
seed_out = Path(sys.argv[1])
seed = int(sys.argv[2])
training = json.loads((seed_out / "training" / "joint_dose_manifest.json").read_text())
expected = {
    "joint_50k": training["checkpoints"]["50000"]["sha256"],
    "joint_200k": training["checkpoints"]["200000"]["sha256"],
}
for model in ("joint_50k", "joint_200k"):
    policy = json.loads((seed_out / "evaluation" / f"{model}_policy.json").read_text())
    assert policy["checkpoint_sha256"] == expected[model]
    for method in ("stochastic_k1", "stochastic_k4"):
        rows = policy["method_results"][method]["episodes_data"]
        assert len(rows) == 100
        assert [(r["env_seed"], r["policy_seed"]) for r in rows] == [
            (53000 + i, 64000 + i) for i in range(100)
        ]
validation = {
    "passed": True,
    "seed": seed,
    "checkpoint_sha256": expected,
    "policy_episodes_per_model_method": 100,
    "policy_episodes_this_seed": 400,
    "evaluation_seeds": {"environment": "53000..53099", "policy": "64000..64099"},
}
(seed_out / "seed_validation.json").write_text(json.dumps(validation, indent=2) + "\n")
PY
  printf 'SEED %s ALL STAGES COMPLETE at %s\n' "$SEED" "$(date -Is)"
done
printf 'ALL JOINT DOSE SEEDS COMPLETE at %s\n' "$(date -Is)"
