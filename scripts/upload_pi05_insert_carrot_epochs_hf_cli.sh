#!/usr/bin/env bash
set -euo pipefail

unset HF_HUB_DISABLE_XET
unset HF_XET_HIGH_PERFORMANCE
export HF_XET_CACHE="/tmp/hf-xet-cli-${SLURM_JOB_ID:-$$}"
mkdir -p "$HF_XET_CACHE"

HF=/scratch/u6pw/ql337.u6pw/projects/lerobot/.venv/bin/hf
ROOT=/scratch/u6pw/ql337.u6pw/projects/lerobot/outputs/pi05_insert_carrot_bf16_4gpu_10epoch_relative_from_base_20260814/checkpoints

"$HF" upload Aikwed/pi0.5-insert-carrot-epoch-3 "$ROOT/002355/pretrained_model" . \
  --repo-type model --no-private --exclude '.cache/**' \
  --commit-message 'Upload pi0.5 insert-carrot epoch 3'

"$HF" upload Aikwed/pi0.5-insert-carrot-epoch-5 "$ROOT/003925/pretrained_model" . \
  --repo-type model --no-private --exclude '.cache/**' \
  --commit-message 'Upload pi0.5 insert-carrot epoch 5'

"$HF" upload Aikwed/pi0.5-insert-carrot-epoch-10 "$ROOT/007850/pretrained_model" . \
  --repo-type model --no-private --exclude '.cache/**' \
  --commit-message 'Upload pi0.5 insert-carrot epoch 10'
