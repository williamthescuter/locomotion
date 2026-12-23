#!/usr/bin/env bash
set -euo pipefail
policy="${1:?Provide a local policy directory or a Hub repository ID}"
output="${2:?Provide a new output directory}"
[[ ! -e "$output" ]] || { printf '%s\n' 'Output already exists' >&2; exit 1; }
lerobot-eval --policy.path="$policy" --policy.device="${DEVICE:-cuda}" \
  --policy.use_amp=false --env.type=pusht --eval.n_episodes="${EPISODES:-100}" \
  --eval.batch_size=1 --eval.use_async_envs=false --eval.max_episode_steps=300 \
  --eval.recording=false --seed=3000 --tf32=true --output_dir="$output"
