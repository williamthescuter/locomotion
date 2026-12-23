#!/usr/bin/env bash
# Preregistered three-independent-seed DSRL continuation confirmation.
# Runs only in this project's own directory and never modifies prior seed-1 data.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HOME="$ROOT/.home"
export PATH="$ROOT/.venv/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:$ROOT/vendor/glew/usr/lib/x86_64-linux-gnu:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"
export D4RL_SUPPRESS_IMPORT_ERROR=1
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

OUT="$ROOT/runs/critic_continuation_multiseed"
PROTOCOL="$ROOT/multiseed_confirmation_protocol.json"
if [[ -e "$OUT" ]]; then
  printf 'Refusing to reuse multiseed output directory: %s\n' "$OUT" >&2
  exit 1
fi
"$ROOT/.venv/bin/python" - "$PROTOCOL" <<'PY'
import json
import sys
p = json.load(open(sys.argv[1]))
assert p["status"] == "fixed_before_training"
assert p["new_independent_training_seeds"] == [2, 3, 4]
assert p["continuation"]["extra_summed_transitions_per_arm"] == 20000
assert p["evaluation"]["full_episodes"]["total_new_full_episodes"] == 1800
PY
mkdir -p "$OUT"
cp "$PROTOCOL" "$OUT/protocol.json"
printf 'CONFIRMATION START at %s\n' "$(date -Is)"

for SEED in 2 3 4; do
  SEED_OUT="$OUT/seed${SEED}"
  BASE="$SEED_OUT/base"
  CONT="$SEED_OUT/continuation"
  EVAL="$SEED_OUT/evaluation"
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
import json
import sys
p = json.load(open(sys.argv[1]))
assert p["seed"] == int(sys.argv[2])
assert p["actual_summed_environment_transitions"] == 92000
assert p["raw_environment_steps_including_initial_collection"] == 400016
assert all(x["zip_corrupt_member"] is None for x in p["checkpoints"])
PY
  printf 'SEED %s BASE TRAINING DONE run=%s at %s\n' "$SEED" "$RUN" "$(date -Is)"

  mkdir -p "$CONT"
  CHECKPOINT="$RUN/checkpoint/final.zip"
  CONFIG="$RUN/.hydra/config.yaml"
  SHARED_REPLAY="$CONT/shared_initial_replay.npz"
  cd "$ROOT/dsrl"
  for MODE in critic_only joint; do
    printf 'SEED %s %s CONTINUATION START at %s\n' "$SEED" "$MODE" "$(date -Is)"
    if [[ "$MODE" == critic_only ]]; then
      REPLAY_ARGS=(--initial-replay-out "$SHARED_REPLAY")
    else
      REPLAY_ARGS=(--initial-replay-in "$SHARED_REPLAY")
    fi
    "$ROOT/.venv/bin/python" train_dsrl_critic_continuation.py \
      --config "$CONFIG" \
      --checkpoint "$CHECKPOINT" \
      --output-dir "$CONT/$MODE" \
      --mode "$MODE" \
      --seed "$SEED" \
      --extra-timesteps 20000 \
      --init-rollout-steps 2001 \
      --save-freq 1250 \
      --replay-buffer-size 200000 \
      "${REPLAY_ARGS[@]}" \
      > "$CONT/${MODE}.log" 2>&1
    printf 'SEED %s %s CONTINUATION DONE at %s\n' "$SEED" "$MODE" "$(date -Is)"
  done
  "$ROOT/.venv/bin/python" - "$CONT" "$SEED" <<'PY'
import json
from pathlib import Path
import sys
import zipfile
out = Path(sys.argv[1])
seed = int(sys.argv[2])
a = json.loads((out / "critic_only" / "continuation_manifest.json").read_text())
b = json.loads((out / "joint" / "continuation_manifest.json").read_text())
assert a["seed"] == b["seed"] == seed
assert a["source_checkpoint_sha256"] == b["source_checkpoint_sha256"]
assert a["actual_extra_summed_transitions"] == b["actual_extra_summed_transitions"] == 20000
assert a["actual_extra_raw_environment_steps"] == b["actual_extra_raw_environment_steps"] == 80000
assert a["extra_critic_gradient_updates"] == b["extra_critic_gradient_updates"] == 50000
assert a["initial_buffer_size"] == b["initial_buffer_size"] == 2001
assert a["initial_replay_sha256"] == b["initial_replay_sha256"]
for key in ("actor", "noise_critic", "entropy_coefficient", "actor_optimizer", "noise_critic_optimizer", "entropy_optimizer"):
    assert a["unchanged"][key], key
for key in ("actor", "action_critic", "noise_critic"):
    assert not b["unchanged"][key], key
for arm in (a, b):
    assert arm["final_zip_corrupt_member"] is None
    for path in (out / arm["mode"] / "checkpoint").glob("*.zip"):
        with zipfile.ZipFile(path) as archive:
            assert archive.testzip() is None, path
summary = {
    "passed": True,
    "seed": seed,
    "source_sha256": a["source_checkpoint_sha256"],
    "extra_transitions_per_arm": 20000,
    "extra_raw_environment_steps_per_arm": 80000,
    "extra_critic_updates_per_arm": 50000,
    "initial_replay_sha256": a["initial_replay_sha256"],
    "critic_only_unchanged": a["unchanged"],
    "joint_unchanged": b["unchanged"],
    "final_sha256": {arm["mode"]: arm["final_checkpoint_sha256"] for arm in (a, b)},
}
(out / "training_validation.json").write_text(json.dumps(summary, indent=2) + "\n")
PY

  mkdir -p "$EVAL"
  for MODEL in source_400k critic_only joint; do
    case "$MODEL" in
      source_400k) EVAL_CHECKPOINT="$CHECKPOINT" ;;
      critic_only) EVAL_CHECKPOINT="$CONT/critic_only/checkpoint/final.zip" ;;
      joint) EVAL_CHECKPOINT="$CONT/joint/checkpoint/final.zip" ;;
    esac
    printf 'SEED %s %s CRITIC AUDIT START at %s\n' "$SEED" "$MODEL" "$(date -Is)"
    "$ROOT/.venv/bin/python" audit_critic_ranking.py \
      --config "$CONFIG" \
      --checkpoint "$EVAL_CHECKPOINT" \
      --output "$EVAL/${MODEL}_critic_audit.json" \
      --states 32 \
      --candidates 4 \
      --followups 4 \
      --env-seed-start 32000 \
      --candidate-policy-seed-start 42000 \
      --followup-policy-seed-start 43000 \
      > "$EVAL/${MODEL}_critic_audit.log" 2>&1
    printf 'SEED %s %s POLICY EVALUATION START at %s\n' "$SEED" "$MODEL" "$(date -Is)"
    "$ROOT/.venv/bin/python" evaluate_dsrl_candidates.py \
      --config "$CONFIG" \
      --checkpoint "$EVAL_CHECKPOINT" \
      --output "$EVAL/${MODEL}_policy.json" \
      --episodes 100 \
      --methods stochastic_k1,stochastic_k4 \
      --env-seed-start 33000 \
      --policy-seed-start 44000 \
      > "$EVAL/${MODEL}_policy.log" 2>&1
    printf 'SEED %s %s EVALUATION DONE at %s\n' "$SEED" "$MODEL" "$(date -Is)"
  done
  "$ROOT/.venv/bin/python" - "$SEED_OUT" "$SEED" <<'PY'
import json
from pathlib import Path
import sys
import numpy as np
seed_out = Path(sys.argv[1])
seed = int(sys.argv[2])
training = json.loads((seed_out / "continuation" / "training_validation.json").read_text())
assert training["passed"] and training["seed"] == seed
expected = {
    "source_400k": training["source_sha256"],
    "critic_only": training["final_sha256"]["critic_only"],
    "joint": training["final_sha256"]["joint"],
}
source_k1 = None
source_candidates = None
for model in ("source_400k", "critic_only", "joint"):
    critic = json.loads((seed_out / "evaluation" / f"{model}_critic_audit.json").read_text())
    policy = json.loads((seed_out / "evaluation" / f"{model}_policy.json").read_text())
    assert critic["checkpoint_sha256"] == policy["checkpoint_sha256"] == expected[model]
    assert critic["states_completed"] == 32 and critic["candidate_k"] == 4 and critic["followups_per_candidate"] == 4
    for i, row in enumerate(critic["states_data"]):
        assert (row["env_seed"], row["candidate_policy_seed"]) == (32000 + i, 42000 + i)
        assert row["followup_policy_seeds"] == list(range(43000 + 4 * i, 43000 + 4 * i + 4))
    for method in ("stochastic_k1", "stochastic_k4"):
        rows = policy["method_results"][method]["episodes_data"]
        assert len(rows) == 100
        assert [(r["env_seed"], r["policy_seed"]) for r in rows] == [(33000 + i, 44000 + i) for i in range(100)]
    if model == "source_400k":
        source_k1 = policy["method_results"]["stochastic_k1"]["episodes_data"]
        source_candidates = [r["realized_discounted_returns"] for r in critic["states_data"]]
    if model == "critic_only":
        current_k1 = policy["method_results"]["stochastic_k1"]["episodes_data"]
        assert all(a["return"] == b["return"] and a["raw_steps"] == b["raw_steps"] for a, b in zip(source_k1, current_k1))
        current_candidates = [r["realized_discounted_returns"] for r in critic["states_data"]]
        assert np.allclose(source_candidates, current_candidates, rtol=0, atol=1e-6)
validation = {
    "passed": True,
    "seed": seed,
    "checkpoint_sha256": expected,
    "critic_states_per_model": 32,
    "candidate_rollouts_per_model": 512,
    "policy_episodes_per_model_method": 100,
    "policy_episodes_this_seed": 600,
    "source_vs_critic_only_k1_exact": True,
    "source_vs_critic_only_candidate_returns_exact_within_1e-6": True,
    "evaluation_seeds": {
        "critic": "env=32000..32031; candidate=42000..42031; followup=43000..43127",
        "policy": "env=33000..33099; policy=44000..44099"
    }
}
(seed_out / "seed_validation.json").write_text(json.dumps(validation, indent=2) + "\n")
PY
  printf 'SEED %s ALL STAGES COMPLETE at %s\n' "$SEED" "$(date -Is)"
done
printf 'ALL THREE INDEPENDENT SEEDS COMPLETE at %s\n' "$(date -Is)"
