#!/usr/bin/env bash
set -euo pipefail

cd /scratch/u6pw/ql337.u6pw/projects/lerobot

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

DATASET_ROOT=/scratch/u6pw/ql337.u6pw/projects/datasets/insert_carrot_into_the_hole
PRETRAINED_PATH=/scratch/u6pw/ql337.u6pw/projects/lerobot/pretrained_models/pi05_base
OUTPUT_DIR=/scratch/u6pw/ql337.u6pw/projects/lerobot/outputs/pi05_insert_carrot_fp32_4gpu_4epoch_relative_20260814

if [[ "$(nvidia-smi --list-gpus | wc -l)" -ne 4 ]]; then
  echo "Expected exactly 4 visible GPUs" >&2
  exit 1
fi
if [[ ! -f "$DATASET_ROOT/meta/stats.absolute_actions.json" ]]; then
  echo "Missing absolute-action stats backup" >&2
  exit 1
fi
if [[ -e "$OUTPUT_DIR" ]]; then
  echo "Output directory already exists: $OUTPUT_DIR" >&2
  exit 1
fi

uv run --no-sync accelerate launch \
  --multi_gpu \
  --num_processes 4 \
  --num_machines 1 \
  --mixed_precision no \
  --dynamo_backend no \
  -m lerobot.scripts.lerobot_train \
  --dataset.repo_id=insert_carrot_into_the_hole \
  --dataset.root="$DATASET_ROOT" \
  --policy.type=pi05 \
  --policy.pretrained_path="$PRETRAINED_PATH" \
  --policy.push_to_hub=false \
  --policy.dtype=float32 \
  --policy.gradient_checkpointing=true \
  --policy.compile_model=false \
  --policy.freeze_vision_encoder=false \
  --policy.train_expert_only=false \
  --policy.use_relative_actions=true \
  --policy.relative_exclude_joints='["gripper"]' \
  --policy.device=cuda \
  --output_dir="$OUTPUT_DIR" \
  --job_name=pi05_insert_carrot_fp32_4gpu_4epoch_relative \
  --batch_size=16 \
  --num_workers=4 \
  --steps=3140 \
  --log_freq=10 \
  --save_checkpoint=true \
  --save_freq=785 \
  --save_checkpoint_to_hub=false \
  --wandb.enable=false
