#!/usr/bin/env bash
# Run only this project's DSRL process; no other user directory or job is touched.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HOME="$ROOT/.home"
export PATH="$ROOT/.venv/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:$ROOT/vendor/glew/usr/lib/x86_64-linux-gnu:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"
export D4RL_SUPPRESS_IMPORT_ERROR=1
export PYTHONUNBUFFERED=1
export CFLAGS="-Wno-error=incompatible-pointer-types -Wno-error=implicit-function-declaration -Wno-error=int-conversion -I$ROOT/vendor/glew/usr/include"
export LDFLAGS="-L$ROOT/vendor/glew/usr/lib/x86_64-linux-gnu"
cd "$ROOT/dsrl"
exec "$ROOT/.venv/bin/python" train_dsrl_limited.py \
  --config-path=cfg/gym \
  --config-name=dsrl_walker.yaml \
  use_wandb=false \
  "$@"
