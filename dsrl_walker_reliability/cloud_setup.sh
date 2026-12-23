#!/usr/bin/env bash
# Install an isolated DSRL runtime. This script never starts model training.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$ROOT/dsrl"
UV="/home/user/.local/bin/uv"
export HOME="$ROOT/.home"
export UV_CACHE_DIR="$ROOT/.uv-cache"
export UV_PYTHON_INSTALL_DIR="$ROOT/.python"
export UV_HTTP_TIMEOUT=300
mkdir -p "$HOME" "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR"

if [ ! -d "$REPO/.git" ]; then
  echo "Missing independent DSRL clone at $REPO" >&2
  exit 2
fi

if [ ! -x "$ROOT/.venv/bin/python" ]; then
  "$UV" venv --python 3.10 "$ROOT/.venv"
fi
PYTHON="$ROOT/.venv/bin/python"
"$UV" pip install --python "$PYTHON" 'pip<25' 'setuptools<66' wheel

# RTX 5090 (sm_120) needs a Blackwell-compatible build. The upstream
# torch==2.4.0 pin cannot execute on this GPU; this is a runtime-only override.
"$UV" pip install --python "$PYTHON" \
  'torch==2.7.0' --index-url https://download.pytorch.org/whl/cu128

"$UV" pip install --python "$PYTHON" \
  'numpy==1.26.4' \
  'gymnasium==1.0.0' \
  'av==12.3.0' \
  'einops==0.8.0' \
  'gdown==5.2.0' \
  'hydra-core==1.3.2' \
  'imageio==2.35.1' \
  'matplotlib==3.7.5' \
  'omegaconf==2.3.0' \
  'pretty_errors==1.2.25' \
  'tqdm==4.66.5' \
  'wandb==0.17.7' 'tensorboard==2.19.0' \
  'pandas' 'cloudpickle' 'patchelf' 'cython<3' \
  'h5py' 'termcolor' 'xmltodict' 'scipy' 'click' 'lockfile' 'fasteners' 'glfw'

# Gym 0.22 metadata is not accepted by current package tooling, so preserve the
# upstream version while installing its dependencies explicitly above/below.
"$UV" pip install --python "$PYTHON" --no-deps 'gym==0.22.0'
"$UV" pip install --python "$PYTHON" --no-deps -e "$REPO/dppo"
"$UV" pip install --python "$PYTHON" --no-deps -e "$REPO/stable-baselines3"

# D4RL and its legacy MuJoCo bindings are installed only into this project.
MUJOCO_DIR="$HOME/.mujoco/mujoco210"
if [ ! -f "$MUJOCO_DIR/bin/libmujoco210.so" ]; then
  mkdir -p "$HOME/.mujoco"
  curl -fL --retry 3 \
    https://mujoco.org/download/mujoco210-linux-x86_64.tar.gz \
    -o "$ROOT/mujoco210-linux-x86_64.tar.gz"
  tar -xzf "$ROOT/mujoco210-linux-x86_64.tar.gz" -C "$HOME/.mujoco"
fi
# Ubuntu 24.04 / GCC 14 compatibility, with all headers and libraries kept local.
if [ ! -f "$ROOT/vendor/glew/usr/include/GL/glu.h" ]; then
  mkdir -p "$ROOT/vendor/packages" "$ROOT/vendor/glew"
  (
    cd "$ROOT/vendor/packages"
    apt-get download libglew-dev libglew2.2 libglu1-mesa-dev libglu1-mesa
  )
  for package in "$ROOT"/vendor/packages/*.deb; do
    dpkg-deb -x "$package" "$ROOT/vendor/glew"
  done
fi
export PATH="$ROOT/.venv/bin:$PATH"
export LD_LIBRARY_PATH="$MUJOCO_DIR/bin:$ROOT/vendor/glew/usr/lib/x86_64-linux-gnu:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"
export MUJOCO_PY_MUJOCO_PATH="$MUJOCO_DIR"
export CFLAGS="-Wno-error=incompatible-pointer-types -Wno-error=implicit-function-declaration -Wno-error=int-conversion -I$ROOT/vendor/glew/usr/include"
export LDFLAGS="-L$ROOT/vendor/glew/usr/lib/x86_64-linux-gnu"
"$UV" pip install --python "$PYTHON" --no-build-isolation 'mujoco-py==2.1.2.14'
"$UV" pip install --python "$PYTHON" --no-deps 'd4rl==1.1'

# The upstream entry imports Robomimic even for the Walker2d Gym path.
"$UV" pip install --python "$PYTHON" 'mujoco==2.3.7' 'opencv-python-headless==4.10.0.84'
"$UV" pip install --python "$PYTHON" --no-deps 'robomimic==0.3.0' 'robosuite==1.4.1'

"$PYTHON" - <<'PY'
import torch
print('python runtime ready')
print('torch', torch.__version__)
print('cuda available', torch.cuda.is_available())
if torch.cuda.is_available():
    print('gpu', torch.cuda.get_device_name(0))
    x = torch.ones(1024, 1024, device='cuda')
    y = x @ x
    torch.cuda.synchronize()
    print('cuda matmul', float(y.mean()))
PY
