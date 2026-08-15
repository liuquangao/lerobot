#!/usr/bin/env bash
set -euo pipefail

# Login nodes have a faster Hub route than compute nodes, while Xet CAS stalls
# on this cluster. Use the streaming legacy HTTPS/LFS path.
export HF_HUB_DISABLE_XET=1

HF=/scratch/u6pw/ql337.u6pw/projects/lerobot/.venv/bin/hf
ROOT=/scratch/u6pw/ql337.u6pw/projects/lerobot/outputs/pi05_insert_carrot_bf16_4gpu_10epoch_relative_from_base_20260814/checkpoints

upload_checkpoint() {
  repo_id="$1"
  checkpoint_step="$2"
  epoch="$3"
  folder="$ROOT/$checkpoint_step/pretrained_model"

  echo "$(date -u +%FT%TZ) WEIGHTS_START $repo_id"
  "$HF" upload "$repo_id" "$folder/model.safetensors" model.safetensors \
    --repo-type model --no-private \
    --commit-message "Upload pi0.5 insert-carrot epoch $epoch weights" --format agent
  echo "$(date -u +%FT%TZ) WEIGHTS_DONE $repo_id"

  "$HF" upload "$repo_id" "$folder" . \
    --repo-type model --no-private --exclude '.cache/**' --exclude model.safetensors \
    --commit-message "Add pi0.5 insert-carrot epoch $epoch processors and configs" --format agent
  echo "$(date -u +%FT%TZ) CHECKPOINT_DONE $repo_id"
}

upload_checkpoint Aikwed/pi0.5-insert-carrot-epoch-3 002355 3
upload_checkpoint Aikwed/pi0.5-insert-carrot-epoch-5 003925 5
upload_checkpoint Aikwed/pi0.5-insert-carrot-epoch-10 007850 10

echo "$(date -u +%FT%TZ) ALL_UPLOADS_DONE"
