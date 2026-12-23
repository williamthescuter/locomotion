#!/usr/bin/env bash
# Independent evaluation-seed holdout for the fixed primary joint-dose contrast.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HOME="$ROOT/.home"
export PATH="$ROOT/.venv/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:$ROOT/vendor/glew/usr/lib/x86_64-linux-gnu:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"
export D4RL_SUPPRESS_IMPORT_ERROR=1
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

OUT="$ROOT/runs/joint_dose_holdout"
PROTOCOL="$ROOT/joint_dose_holdout_protocol.json"
if [[ -e "$OUT" ]]; then
  printf 'Refusing to reuse joint-dose holdout directory: %s\n' "$OUT" >&2
  exit 1
fi
"$ROOT/.venv/bin/python" - "$PROTOCOL" <<'PY'
import json
import sys
p = json.load(open(sys.argv[1]))
assert p["status"] == "fixed_before_joint_results_observed"
assert p["independent_training_seeds"] == [2, 3, 4]
assert p["evaluation"]["new_full_episodes"] == 900
assert p["evaluation"]["environment_seeds"] == "73000..73099"
assert p["evaluation"]["policy_seeds"] == "74000..74099"
PY
mkdir -p "$OUT"
cp "$PROTOCOL" "$OUT/protocol.json"
printf 'JOINT DOSE HOLDOUT START at %s\n' "$(date -Is)"

for SEED in 2 3 4; do
  SOURCE_ROOT="$ROOT/runs/critic_continuation_multiseed/seed${SEED}"
  RUN="$(cat "$SOURCE_ROOT/run_path.txt")"
  CONFIG="$RUN/.hydra/config.yaml"
  SEED_OUT="$OUT/seed${SEED}"
  mkdir -p "$SEED_OUT"
  for MODEL in source_0 actor_200k joint_200k; do
    case "$MODEL" in
      source_0) CHECKPOINT="$RUN/checkpoint/final.zip" ;;
      actor_200k) CHECKPOINT="$ROOT/runs/actor_dose_multiseed/seed${SEED}/training/actor_200000.zip" ;;
      joint_200k) CHECKPOINT="$ROOT/runs/joint_dose_multiseed/seed${SEED}/training/joint_200000.zip" ;;
    esac
    test -f "$CHECKPOINT"
    printf 'SEED %s %s HOLDOUT START at %s\n' "$SEED" "$MODEL" "$(date -Is)"
    cd "$ROOT/dsrl"
    "$ROOT/.venv/bin/python" evaluate_dsrl_candidates.py \
      --config "$CONFIG" \
      --checkpoint "$CHECKPOINT" \
      --output "$SEED_OUT/${MODEL}_policy.json" \
      --episodes 100 \
      --methods stochastic_k1 \
      --env-seed-start 73000 \
      --policy-seed-start 74000 \
      > "$SEED_OUT/${MODEL}_policy.log" 2>&1
    printf 'SEED %s %s HOLDOUT DONE at %s\n' "$SEED" "$MODEL" "$(date -Is)"
  done

  "$ROOT/.venv/bin/python" - "$ROOT" "$SEED_OUT" "$SEED" <<'PY'
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
out = Path(sys.argv[2])
seed = int(sys.argv[3])
actor = json.loads((root / f"runs/actor_dose_multiseed/seed{seed}/training/actor_dose_manifest.json").read_text())
joint = json.loads((root / f"runs/joint_dose_multiseed/seed{seed}/training/joint_dose_manifest.json").read_text())
expected = {
    "source_0": actor["source_checkpoint_sha256"],
    "actor_200k": actor["checkpoints"]["200000"]["sha256"],
    "joint_200k": joint["checkpoints"]["200000"]["sha256"],
}
for model, expected_hash in expected.items():
    policy = json.loads((out / f"{model}_policy.json").read_text())
    assert policy["training_seed"] == seed
    assert policy["checkpoint_sha256"] == expected_hash
    rows = policy["method_results"]["stochastic_k1"]["episodes_data"]
    assert len(rows) == 100
    assert [(r["env_seed"], r["policy_seed"]) for r in rows] == [
        (73000 + i, 74000 + i) for i in range(100)
    ]
(out / "validation.json").write_text(json.dumps({
    "passed": True,
    "seed": seed,
    "checkpoint_sha256": expected,
    "episodes_per_model": 100,
    "evaluation_seeds": {"environment": "73000..73099", "policy": "74000..74099"},
}, indent=2) + "\n")
PY
  printf 'SEED %s HOLDOUT COMPLETE at %s\n' "$SEED" "$(date -Is)"
done
printf 'ALL JOINT DOSE HOLDOUT SEEDS COMPLETE at %s\n' "$(date -Is)"
