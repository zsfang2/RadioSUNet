#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${SUNET_DATASET_ROOT:?Set SUNET_DATASET_ROOT=/path/to/RadioMapSeer}"
SUNET_ARTIFACT_ROOT="${SUNET_ARTIFACT_ROOT:-${PROJECT_ROOT}/artifacts}"
GPU="${GPU:-0}"

python "${PROJECT_ROOT}/scripts/train_supervised_unet.py" \
  --dataset_root "${SUNET_DATASET_ROOT}" \
  --output_dir "${SUNET_ARTIFACT_ROOT}/checkpoints/radiomapseer_sparse_supervised_unet_dpm_c1" \
  --gain_modes DPM \
  --sparse_counts 5,9,25 \
  --batch_size 8 \
  --max_steps 100000 \
  --mixed_precision fp16 \
  --channels_last \
  --allow_tf32 \
  -gpu "${GPU}"
