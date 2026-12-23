#!/usr/bin/env bash
# Run preregistered holdout and analyses only after the main joint-dose run succeeds.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
MAIN_LOG="$ROOT/runs/joint_dose_driver.log"
HOLDOUT_LOG="$ROOT/runs/joint_dose_holdout_driver.log"

mapfile -t MAIN_PIDS < <(pgrep -f '^bash run_joint_dose_multiseed.sh$' || true)
if [[ "${#MAIN_PIDS[@]}" -gt 1 ]]; then
  printf 'Expected at most one main joint-dose driver, found: %s\n' "${MAIN_PIDS[*]}" >&2
  exit 1
fi
if [[ "${#MAIN_PIDS[@]}" -eq 1 ]]; then
  printf 'WAITING FOR MAIN JOINT DOSE PID %s at %s\n' "${MAIN_PIDS[0]}" "$(date -Is)"
  while kill -0 "${MAIN_PIDS[0]}" 2>/dev/null; do
    sleep 30
  done
fi

LAST_LINE="$(tail -n 1 "$MAIN_LOG")"
if [[ "$LAST_LINE" != "ALL JOINT DOSE SEEDS COMPLETE at "* ]]; then
  printf 'Main joint-dose run did not reach its success sentinel: %s\n' "$LAST_LINE" >&2
  exit 1
fi

"$ROOT/.venv/bin/python" - "$ROOT" <<'PY'
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
for seed in (2, 3, 4):
    path = root / f"runs/joint_dose_multiseed/seed{seed}/seed_validation.json"
    validation = json.loads(path.read_text())
    assert validation["passed"] is True and validation["seed"] == seed
print("ALL MAIN JOINT DOSE VALIDATIONS PASSED")
PY

if [[ -e "$ROOT/runs/joint_dose_holdout" ]]; then
  printf 'Refusing to start a duplicate holdout: output already exists\n' >&2
  exit 1
fi
printf 'STARTING PREREGISTERED HOLDOUT at %s\n' "$(date -Is)"
bash "$ROOT/run_joint_dose_holdout.sh" > "$HOLDOUT_LOG" 2>&1
HOLDOUT_LAST_LINE="$(tail -n 1 "$HOLDOUT_LOG")"
if [[ "$HOLDOUT_LAST_LINE" != "ALL JOINT DOSE HOLDOUT SEEDS COMPLETE at "* ]]; then
  printf 'Holdout did not reach its success sentinel: %s\n' "$HOLDOUT_LAST_LINE" >&2
  exit 1
fi

printf 'HOLDOUT COMPLETE; STARTING ANALYSES at %s\n' "$(date -Is)"
"$ROOT/.venv/bin/python" "$ROOT/runs/analyze_joint_dose_multiseed.py"
"$ROOT/.venv/bin/python" "$ROOT/runs/analyze_joint_dose_holdout.py"
printf 'ALL JOINT DOSE FOLLOWUP COMPLETE at %s\n' "$(date -Is)"
