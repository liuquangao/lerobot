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

# Login-node TMPDIR points at a node-local path that does not exist on compute
# nodes. Give PyTorch/Inductor a writable per-job cache directory instead.
RUNTIME_TMPDIR="/tmp/lerobot-${SLURM_JOB_ID:-$$}"
mkdir -p "$RUNTIME_TMPDIR"
export TMPDIR="$RUNTIME_TMPDIR"
export TORCHINDUCTOR_CACHE_DIR="$RUNTIME_TMPDIR/torchinductor"

DATASET_ROOT=/scratch/u6pw/ql337.u6pw/projects/datasets/insert_carrot_into_the_hole
PRETRAINED_PATH=/scratch/u6pw/ql337.u6pw/projects/lerobot/pretrained_models/pi05_base
OUTPUT_DIR=${OUTPUT_DIR:-/scratch/u6pw/ql337.u6pw/projects/lerobot/outputs/pi05_insert_carrot_bf16_4gpu_4epoch_relative_20260814}
TRAIN_STEPS=${TRAIN_STEPS:-3140}
SAVE_FREQ=${SAVE_FREQ:-785}
JOB_NAME=${JOB_NAME:-pi0.5_insert_carrot_bf16_4gpu_4epoch_relative}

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
  --mixed_precision bf16 \
  --dynamo_backend no \
  -m lerobot.scripts.lerobot_train \
  --dataset.repo_id=insert_carrot_into_the_hole \
  --dataset.root="$DATASET_ROOT" \
  --policy.type=pi05 \
  --policy.pretrained_path="$PRETRAINED_PATH" \
  --policy.push_to_hub=false \
  --policy.dtype=bfloat16 \
  --policy.gradient_checkpointing=true \
  --policy.compile_model=false \
  --policy.freeze_vision_encoder=false \
  --policy.train_expert_only=false \
  --policy.use_relative_actions=true \
  --policy.relative_exclude_joints='["gripper"]' \
  --policy.device=cuda \
  --output_dir="$OUTPUT_DIR" \
  --job_name="$JOB_NAME" \
  --batch_size=16 \
  --num_workers=4 \
  --steps="$TRAIN_STEPS" \
  --log_freq=10 \
  --save_checkpoint=true \
  --save_freq="$SAVE_FREQ" \
  --save_training_state=false \
  --save_checkpoint_to_hub=false \
  --wandb.enable=true \
  --wandb.project=lerobot \
  --wandb.disable_artifact=true
