#!/usr/bin/env bash
# Start the validated 20,000-step DP PushT experiment inside tmux.
# Training hyperparameters come from the saved YAML snapshot.
set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${1:?Usage: bash scripts/run_training.sh /path/to/original-training-config.yaml}"
OUTPUT_DIR="${PROJECT_ROOT}/outputs/training/dp_pusht_scratch"
RUN_ID="dp_pusht_scratch_$(date +%Y%m%d_%H%M%S)_$$"
RECORD_DIR="${PROJECT_ROOT}/outputs/logs/${RUN_ID}"
CONFIG_SNAPSHOT="${RECORD_DIR}/config.yaml"
LOG_FILE="${RECORD_DIR}/train.log"
SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"

if [[ -z "${TMUX:-}" ]]; then
    echo "ERROR: Start this training inside tmux." >&2
    echo "First run: tmux new-session -A -s dp-training" >&2
    exit 1
fi

if [[ ! -s "${CONFIG}" ]]; then
    echo "ERROR: Missing or empty config: ${CONFIG}" >&2
    exit 1
fi

if [[ -e "${OUTPUT_DIR}" ]]; then
    echo "ERROR: Training output already exists: ${OUTPUT_DIR}" >&2
    echo "Existing results were preserved. Do not delete them or start a duplicate run." >&2
    exit 1
fi

CONFIG="$(readlink -f -- "$CONFIG")"
cd "${PROJECT_ROOT}"
# Do not create OUTPUT_DIR; LeRobot must create it itself.
mkdir -p "${RECORD_DIR}" "${PROJECT_ROOT}/outputs/training"
cp "${CONFIG}" "${CONFIG_SNAPSHOT}"
cp "${SCRIPT_PATH}" "${RECORD_DIR}/launch.sh"
export PYTHONUNBUFFERED=1

TRAIN_COMMAND=(
    lerobot-train
    "--config_path=${CONFIG_SNAPSHOT}"
    "--output_dir=${OUTPUT_DIR}"
    --job_name=dp_pusht_scratch
    --resume=false
)

{
    echo "DP PushT training from scratch"
    echo "Start: $(date --iso-8601=seconds)"
    echo "Tmux session: $(tmux display-message -p '#S')"
    echo "Config snapshot: ${CONFIG_SNAPSHOT}"
    echo "Training output: ${OUTPUT_DIR}"
    echo "Run records: ${RECORD_DIR}"
    echo "Log: ${LOG_FILE}"

    python -c 'import sys, torch; from importlib.metadata import version; print("Python:", sys.version); print("Executable:", sys.executable); print("LeRobot:", version("lerobot")); print("Torch:", torch.__version__); print("CUDA runtime:", torch.version.cuda); assert torch.cuda.is_available(), "CUDA unavailable; training stopped."; print("GPU:", torch.cuda.get_device_name(0))'
    nvidia-smi
    python -m pip freeze > "${RECORD_DIR}/pip-freeze.txt"

    printf 'Command: '
    printf '%q ' "${TRAIN_COMMAND[@]}"
    printf '\n'
    "${TRAIN_COMMAND[@]}"

    echo "TRAINING COMPLETED SUCCESSFULLY"
    echo "End: $(date --iso-8601=seconds)"
    echo "Training output: ${OUTPUT_DIR}"
    echo "Run records: ${RECORD_DIR}"
} 2>&1 | tee "${LOG_FILE}"
