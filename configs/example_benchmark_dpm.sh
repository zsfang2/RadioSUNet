#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${SUNET_DATASET_ROOT:?Set SUNET_DATASET_ROOT=/path/to/RadioMapSeer}"
SUNET_ARTIFACT_ROOT="${SUNET_ARTIFACT_ROOT:-${PROJECT_ROOT}/artifacts}"
CHECKPOINT="${CHECKPOINT:-${SUNET_ARTIFACT_ROOT}/checkpoints/radiomapseer_sparse_supervised_unet_dpm_c1/best.pt}"
GPUS_TEXT="${GPUS:-0}"
read -r -a GPU_LIST <<< "${GPUS_TEXT}"
MAX_PARALLEL="${MAX_PARALLEL:-${#GPU_LIST[@]}}"

python "${PROJECT_ROOT}/scripts/benchmark_supervised_unet_parallel.py" \
  --dataset_root "${SUNET_DATASET_ROOT}" \
  --checkpoint "${CHECKPOINT}" \
  --output_dir "${SUNET_ARTIFACT_ROOT}/results/c1_supervised_unet_full_dpm_parallel" \
  --gain_modes DPM \
  --sampling_counts 5 9 25 \
  --split test \
  --num_samples -1 \
  --save_outputs input_star raw projected label mask \
  --gpus "${GPU_LIST[@]}" \
  --max_parallel "${MAX_PARALLEL}"
