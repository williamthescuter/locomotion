#!/usr/bin/env bash
# After the independent 400k run finishes its initial audits, run the two
# pre-registered fresh confirmations. Never overwrite an existing result.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HOME="$ROOT/.home"
export PATH="$ROOT/.venv/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:$ROOT/vendor/glew/usr/lib/x86_64-linux-gnu:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"
export D4RL_SUPPRESS_IMPORT_ERROR=1
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

ready=0
for _ in $(seq 1 240); do
  if "$ROOT/.venv/bin/python" - "$ROOT" > /dev/null 2>&1 <<'PY'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
new = root / "runs" / "400k_seed1"
for name in ["paired_dev.json", "paired_fresh.json"]:
    data = json.loads((new / name).read_text())
    assert set(data["method_results"]) == {"stochastic_k1", "stochastic_k4"}
    assert all(len(v["episodes_data"]) == 20 for v in data["method_results"].values())
audit = json.loads((new / "critic_audit.json").read_text())
assert audit["states_completed"] == 16 and "summary" in audit
policy = json.loads((root / "runs" / "policy_confirmation_100" / "100k_seed1.json").read_text())
assert all(len(v["episodes_data"]) == 100 for v in policy["method_results"].values())
fresh = json.loads((root / "runs" / "fresh_critic_confirmation" / "100k_seed1.json").read_text())
assert fresh["states_completed"] == 32 and "summary" in fresh
PY
  then
    ready=1
    break
  fi
  sleep 30
done
if [[ "$ready" != 1 ]]; then
  echo "Timed out waiting for the extended run and original confirmations" >&2
  exit 1
fi

RUN="$(cat "$ROOT/runs/400k_seed1/run_path.txt")"
cd "$ROOT/dsrl"

OUT="$ROOT/runs/fresh_critic_confirmation"
test ! -e "$OUT/400k_seed1.json"
printf 'START extended fresh critic confirmation at %s\n' "$(date -Is)"
"$ROOT/.venv/bin/python" "$ROOT/audit_critic_ranking.py" \
  --config "$RUN/.hydra/config.yaml" \
  --checkpoint "$RUN/checkpoint/final.zip" \
  --output "$OUT/400k_seed1.json" \
  --states 32 \
  --candidates 4 \
  --followups 4 \
  --env-seed-start 13000 \
  --candidate-policy-seed-start 24000 \
  --followup-policy-seed-start 25000 \
  --save-candidates \
  > "$OUT/400k_seed1.log" 2>&1

OUT="$ROOT/runs/policy_confirmation_100"
test ! -e "$OUT/400k_seed1.json"
printf 'START extended 100-episode policy confirmation at %s\n' "$(date -Is)"
"$ROOT/.venv/bin/python" "$ROOT/evaluate_dsrl_candidates.py" \
  --config "$RUN/.hydra/config.yaml" \
  --checkpoint "$RUN/checkpoint/final.zip" \
  --output "$OUT/400k_seed1.json" \
  --episodes 100 \
  --methods stochastic_k1,stochastic_k4 \
  --env-seed-start 14000 \
  --policy-seed-start 26000 \
  > "$OUT/400k_seed1.log" 2>&1
printf 'ALL EXTENDED FOLLOW-UP CONFIRMATIONS COMPLETE at %s\n' "$(date -Is)"
