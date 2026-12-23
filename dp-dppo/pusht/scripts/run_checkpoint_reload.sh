#!/usr/bin/env bash
# Reload the user's five-step checkpoint and run a short PushT rollout.
# This is a loading/inference check, not a task-performance benchmark.
set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
POLICY_DIR="${PROJECT_ROOT}/outputs/training/dp_pusht_smoke_test/checkpoints/000005/pretrained_model"
RUN_ID="dp_pusht_smoke_reload_$(date +%Y%m%d_%H%M%S)_$$"
OUTPUT_DIR="${PROJECT_ROOT}/outputs/evaluation/${RUN_ID}"
LOG_DIR="${PROJECT_ROOT}/outputs/logs"
LOG_FILE="${LOG_DIR}/${RUN_ID}.log"

cd "${PROJECT_ROOT}"

for filename in config.json model.safetensors policy_preprocessor.json policy_postprocessor.json; do
    if [[ ! -s "${POLICY_DIR}/${filename}" ]]; then
        echo "ERROR: Missing or empty file: ${POLICY_DIR}/${filename}" >&2
        exit 1
    fi
done

if [[ -e "${OUTPUT_DIR}" || -e "${LOG_FILE}" ]]; then
    echo "ERROR: This run already exists. Run the script again for a new run ID." >&2
    exit 1
fi

# Create only the log directory and the evaluation PARENT directory.
# LeRobot itself creates OUTPUT_DIR.
mkdir -p "${LOG_DIR}" "${PROJECT_ROOT}/outputs/evaluation"
export PYTHONUNBUFFERED=1

EVAL_COMMAND=(
    lerobot-eval
    "--policy.path=${POLICY_DIR}"
    --policy.device=cuda
    --policy.use_amp=false
    --env.type=pusht
    --eval.n_episodes=1
    --eval.batch_size=1
    --eval.use_async_envs=false
    --eval.max_episode_steps=16
    --eval.recording=false
    --seed=1000
    --tf32=true
    "--output_dir=${OUTPUT_DIR}"
    "--job_name=${RUN_ID}"
)

{
    echo "DP PushT checkpoint reload check"
    echo "Start: $(date --iso-8601=seconds)"
    echo "Policy: ${POLICY_DIR}"
    echo "Output: ${OUTPUT_DIR}"
    echo "Log: ${LOG_FILE}"
    echo "Purpose: loading and short inference only; ignore the success rate."

    python -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable; stop this check."; print("GPU:", torch.cuda.get_device_name(0))'

    printf 'Command: '
    printf '%q ' "${EVAL_COMMAND[@]}"
    printf '\n'
    "${EVAL_COMMAND[@]}"

    echo "CHECKPOINT RELOAD TEST PASSED"
    echo "End: $(date --iso-8601=seconds)"
    echo "Results: ${OUTPUT_DIR}"
    echo "Log: ${LOG_FILE}"
} 2>&1 | tee "${LOG_FILE}"
