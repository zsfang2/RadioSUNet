# SUNet

SUNet is a standalone supervised sparse U-Net baseline for RadioMapSeer radio-map reconstruction.

The task is to recover a complete radio map from building geometry and sparse radio measurements:

```text
input  = [building_map, sparse_radio_measurement, observation_mask]
output = full_radio_map
```

This repository contains the supervised U-Net baseline only. It has no runtime dependency on the original `rmfm` project.

## Quick Start

```bash
git clone <repo-url> SUNet
cd SUNet

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

export SUNET_DATASET_ROOT=/path/to/RadioMapSeer
export SUNET_ARTIFACT_ROOT=$PWD/artifacts
```

Run a DPM training job:

```bash
bash configs/example_train_dpm.sh
```

Run a DPM benchmark after training:

```bash
GPUS="0 1 2 3" bash configs/example_benchmark_dpm.sh
```

For a fast smoke test with an existing checkpoint:

```bash
python scripts/sample_supervised_unet.py \
  --dataset_root "$SUNET_DATASET_ROOT" \
  --checkpoint /path/to/best.pt \
  --output_dir /tmp/sunet_smoke \
  --gain_mode DPM \
  --split test \
  --sampling_count 5 \
  --num_samples 1 \
  --save_outputs none \
  --device cpu \
  --dtype fp32
```

Expected smoke-test outputs:

```text
/tmp/sunet_smoke/DPM/k_0005/metrics.csv
/tmp/sunet_smoke/DPM/k_0005/summary.json
```

## Repository Layout

```text
SUNet/
  README.md
  requirements.txt
  configs/
    example_train_dpm.sh
    example_benchmark_dpm.sh
  scripts/
    train_supervised_unet.py
    sample_supervised_unet.py
    benchmark_supervised_unet_parallel.py
  sunet/
    data.py
    device.py
    heatmap.py
    io.py
    masks.py
    metrics.py
    modeling_supervised_unet.py
    paths.py
    sparse.py
```

## Method

For each sample, SUNet uses:

```text
radio map label: gain/{mode}/{city_id}_{source_id}.png
building map:    png/buildings_complete/{city_id}.png
```

At training and inference time, the network input is exactly three channels:

```text
channel 0: building mask
channel 1: sparse radio measurement
channel 2: observation mask
```

The dataset loader checks antenna files for index consistency, but the supervised C1 model does not pass antenna/source maps, cars maps, roads, polygons, or viridis images into the network.

Training, inference, and metrics use the original grayscale `gain/` PNGs. RGB or viridis images are visualization artifacts and should not be used as model input or labels.

## Requirements

The tested environment uses Python 3.10 and CUDA-enabled PyTorch.

```bash
python -m pip install -r requirements.txt
```

If PyTorch is not already installed, install the CUDA build that matches your machine from the official PyTorch index, then install the remaining requirements.

## Dataset Layout

Set:

```bash
export SUNET_DATASET_ROOT=/path/to/RadioMapSeer
```

The expected RadioMapSeer layout is:

```text
RadioMapSeer/
  gain/
    DPM/{city_id}_{source_id}.png
    IRT2/{city_id}_{source_id}.png
    IRT4/{city_id}_{source_id}.png
  png/
    antennas/{city_id}_{source_id}.png
    buildings_complete/{city_id}.png
    cars/{city_id}.png
```

For the main DPM experiment, only `gain/DPM` and `png/buildings_complete` are used as model signal. `png/antennas` is currently required by the loader for validation, but it is not part of the network input.

## Runtime Paths

By default, paths are relative to the repository root:

```text
dataset:     data/RadioMapSeer
checkpoints: artifacts/checkpoints
results:     artifacts/results
```

Use environment variables or CLI arguments to override them:

```bash
export SUNET_DATASET_ROOT=/path/to/RadioMapSeer
export SUNET_ARTIFACT_ROOT=/path/to/artifacts
export SUNET_CHECKPOINT_ROOT=/path/to/checkpoints
export SUNET_RESULT_ROOT=/path/to/results
```

Relevant command-line arguments:

```text
--dataset_root
--output_dir
--checkpoint
```

## Reproducibility

The training script performs a city-level random split using `--seed`:

```text
train/val/test cities are disjoint
all source maps from the same city stay in the same split
```

The generated split is saved to:

```text
{checkpoint_dir}/city_splits.json
```

Evaluation uses `checkpoint.parent / city_splits.json` by default. To reproduce a specific split or evaluate a checkpoint stored elsewhere, pass:

```bash
--split_file /path/to/city_splits.json
```

Sparse measurements are exact-K samples. Sampling avoids buildings by drawing only from pixels where `building <= 0.5`. The random mask is deterministic for a fixed `--seed`, frame path, and `--sampling_count`.

The model target defaults to `--data_channels 3`, where the grayscale radio map is repeated across three output channels for compatibility with the original checkpoint format. Semantically, it remains one scalar radio map.

## Training

Train the DPM supervised U-Net baseline:

```bash
python scripts/train_supervised_unet.py \
  --dataset_root "$SUNET_DATASET_ROOT" \
  --output_dir "$SUNET_ARTIFACT_ROOT/checkpoints/radiomapseer_sparse_supervised_unet_dpm_c1" \
  --gain_modes DPM \
  --sparse_counts 5,9,25 \
  --batch_size 8 \
  --max_steps 100000 \
  --mixed_precision fp16 \
  --channels_last \
  --allow_tf32 \
  -gpu 0
```

Training writes:

```text
best.pt
latest.pt
final.pt
checkpoint_step_*.pt
city_splits.json
train_args.json
train_log.csv
train_log.jsonl
```

Resume training:

```bash
python scripts/train_supervised_unet.py \
  --resume "$SUNET_ARTIFACT_ROOT/checkpoints/radiomapseer_sparse_supervised_unet_dpm_c1/latest.pt" \
  --output_dir "$SUNET_ARTIFACT_ROOT/checkpoints/radiomapseer_sparse_supervised_unet_dpm_c1" \
  --dataset_root "$SUNET_DATASET_ROOT" \
  --gain_modes DPM \
  -gpu 0
```

Keep architecture arguments the same when resuming; the script validates the checkpoint model config.

## Single-Setting Evaluation

Evaluate 700 test images with 25 sparse samples per image:

```bash
python scripts/sample_supervised_unet.py \
  --dataset_root "$SUNET_DATASET_ROOT" \
  --checkpoint "$SUNET_ARTIFACT_ROOT/checkpoints/radiomapseer_sparse_supervised_unet_dpm_c1/best.pt" \
  --output_dir "$SUNET_ARTIFACT_ROOT/results/single_dpm_k25" \
  --gain_mode DPM \
  --split test \
  --sampling_count 25 \
  --num_samples 700 \
  --save_outputs input_star raw projected label mask \
  --dtype fp16 \
  -gpu 0
```

Use `--num_samples -1` for the full selected split. Use `--save_outputs none` for fast metric-only evaluation.

The output directory is:

```text
{output_dir}/{gain_mode}/k_0025/
```

It contains:

```text
metrics.csv
summary.json
input_star/   sparse input with red stars on sampled locations
input/        sparse input image, if requested
raw/          direct model output, if requested
projected/    output with observed pixels replaced by measurements, if requested
label/        ground-truth radio map visualization, if requested
masks/        sampled mask arrays, if requested
```

## Multi-GPU Benchmark

The benchmark launcher runs multiple `gain_mode x sampling_count` jobs in parallel.

```bash
python scripts/benchmark_supervised_unet_parallel.py \
  --dataset_root "$SUNET_DATASET_ROOT" \
  --checkpoint "$SUNET_ARTIFACT_ROOT/checkpoints/radiomapseer_sparse_supervised_unet_dpm_c1/best.pt" \
  --output_dir "$SUNET_ARTIFACT_ROOT/results/c1_supervised_unet_full_dpm_parallel" \
  --gain_modes DPM \
  --sampling_counts 5 9 25 \
  --split test \
  --num_samples -1 \
  --save_outputs input_star raw projected label mask \
  --gpus 0 1 2 3 \
  --max_parallel 4
```

The benchmark writes:

```text
protocol.json
benchmark_summary.csv
logs/{mode}_k_XXXX_gpuY.log
supervised_unet/{mode}/k_XXXX/metrics.csv
supervised_unet/{mode}/k_XXXX/summary.json
```

For quick validation before a full run:

```bash
python scripts/benchmark_supervised_unet_parallel.py \
  --checkpoint /path/to/best.pt \
  --output_dir /tmp/sunet_quick_eval \
  --gain_modes DPM \
  --sampling_counts 5 25 \
  --split test \
  --num_samples 20 \
  --save_outputs none \
  --gpus 0 \
  --max_parallel 1
```

## Cross-Mode Evaluation

To test a DPM-trained checkpoint on IRT4 without retraining:

```bash
python scripts/sample_supervised_unet.py \
  --dataset_root "$SUNET_DATASET_ROOT" \
  --checkpoint "$SUNET_ARTIFACT_ROOT/checkpoints/radiomapseer_sparse_supervised_unet_dpm_c1/best.pt" \
  --output_dir "$SUNET_ARTIFACT_ROOT/results/dpm_model_on_irt4" \
  --gain_mode IRT4 \
  --split test \
  --sampling_count 25 \
  --num_samples -1 \
  --save_outputs none \
  -gpu 0
```

The test split still comes from the checkpoint split file unless `--split_file` is provided.

## Metrics

Each sample records full-image and unobserved-region metrics:

```text
raw_*                  direct model output
projected_*            observed pixels replaced by sparse measurements
raw_unobserved_*       direct output on unobserved valid pixels only
projected_unobserved_* projected output on unobserved valid pixels only
```

Main metrics:

```text
PSNR, SSIM, MSE, NMSE, RMSE, MAE
```

Masked/unobserved metrics omit SSIM. Runtime and CUDA memory statistics are also written when CUDA is used.

Metrics are computed after mapping tensors from `[-1,1]` to `[0,1]`. For the common 2D RadioMapSeer mapping:

```text
P_L = -147 + 100 * x_01
RSS = -124 + 100 * x_01   when P_Tx = 23 dBm
```

Therefore:

```text
RMSE_dB = 100 * RMSE_[0,1]
MAE_dB  = 100 * MAE_[0,1]
MSE_dB2 = 10000 * MSE_[0,1]
```

For example, `projected_rmse_mean = 0.0242` corresponds to about `2.42 dB` RMSE.

## GPU Selection

All scripts use the same GPU rule:

```bash
-gpu 0
-gpu 1
```

`-gpu x` maps to `cuda:x` among the currently visible CUDA devices and overrides `--device`.

## GitHub Release Checklist

Do not commit datasets, checkpoints, results, logs, or Python cache files. The `.gitignore` excludes common generated paths, including `data/`, `artifacts/`, `*.pt`, `*.npy`, and `__pycache__/`.

If you publish trained weights separately, include the matching files with the checkpoint:

```text
best.pt
city_splits.json
train_args.json
```

Those files are needed to reproduce the evaluation split and model configuration.
