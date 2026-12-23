#!/usr/bin/env bash
# Serialize the extended training retry after this project's conservative
# evaluation, then run all pre-registered extended confirmations.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ready=0
for _ in $(seq 1 240); do
  if "$ROOT/.venv/bin/python" - "$ROOT" > /dev/null 2>&1 <<'PY'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
path = root / "runs" / "conservative_policy_confirmation_100" / "100k_seed1.json"
data = json.loads(path.read_text())
expected = {"stochastic_k1", "stochastic_k4", "stochastic_k4_conservative_0p5"}
assert set(data["method_results"]) == expected
assert all(len(data["method_results"][m]["episodes_data"]) == 100 for m in expected)
PY
  then
    ready=1
    break
  fi
  sleep 30
done
if [[ "$ready" != 1 ]]; then
  echo "Timed out waiting for this project's conservative evaluation" >&2
  exit 1
fi
bash "$ROOT/run_extended_seed1.sh"
bash "$ROOT/run_extended_followup.sh"
