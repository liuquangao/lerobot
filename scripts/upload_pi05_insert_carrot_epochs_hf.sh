#!/usr/bin/env bash
set -euo pipefail

# Xet stalls indefinitely on this cluster's outbound path. Force the legacy
# HTTPS/LFS uploader, whose byte progress is visible and resumable.
unset HF_HUB_DISABLE_PROGRESS_BARS
export HF_HUB_DISABLE_XET=1

exec /scratch/u6pw/ql337.u6pw/projects/lerobot/.venv/bin/python \
  /scratch/u6pw/ql337.u6pw/projects/lerobot/scripts/upload_pi05_insert_carrot_epochs_hf.py
