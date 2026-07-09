#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sunet.data import (  # noqa: E402
    RadioMapSeerFlowDataset,
    filter_excluded_samples,
    filter_samples_by_city,
    list_radiomapseer_samples,
    load_sample_exclusion_file,
    select_samples_per_city,
)
from sunet.device import add_gpu_argument, resolve_torch_device  # noqa: E402
from sunet.io import save_mask, save_tensor_image, save_tensor_image_with_mask_stars, tensor_to_float01  # noqa: E402
from sunet.masks import build_measurement, make_exact_k_mask, mask_to_tensor, stable_int_seed  # noqa: E402
from sunet.metrics import (  # noqa: E402
    RECONSTRUCTION_SUMMARY_KEYS,
    compute_masked_metrics,
    compute_metrics,
    summarize_metric_keys,
    write_metrics_csv,
    write_summary_json,
)
from sunet.modeling_supervised_unet import load_model_from_checkpoint, parse_dtype  # noqa: E402
from sunet.paths import DEFAULT_DATASET_ROOT, DEFAULT_SUPERVISED_UNET_RESULT_ROOT  # noqa: E402


def count_tag(value: int) -> str:
    return f"k_{value:04d}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample supervised C1 Raster-Sparse UNet with exact-K sparse conditions.")
    parser.add_argument("--dataset_root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_SUPERVISED_UNET_RESULT_ROOT)
    parser.add_argument("--gain_mode", type=str, default="DPM")
    parser.add_argument("--split", choices=["all", "train", "val", "test"], default="test")
    parser.add_argument("--split_file", type=Path, default=None)
    parser.add_argument("--exclude_file", type=Path, default=None, help="Optional JSON blacklist for modes/cities/frames/samples to skip.")
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--data_channels", type=int, choices=[1, 3], default=3)
    parser.add_argument("--heatmap_sigma", type=float, default=20.0)
    parser.add_argument("--third_channel", choices=["auto", "ones", "zeros", "cars"], default="auto")
    parser.add_argument("--sampling_count", type=int, required=True)
    parser.add_argument("--num_samples", type=int, default=50)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--samples_per_city", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--measurement_noise_std", type=float, default=0.0)
    parser.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="fp16")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--save_outputs",
        choices=["all", "none", "input", "input_star", "raw", "projected", "label", "mask"],
        nargs="+",
        default=["all"],
        help="Select saved artifacts. Default keeps previous behavior and saves all images plus masks.",
    )
    parser.add_argument("--png_compress_level", type=int, default=1, help="PNG compression level, 0-9. Lower is faster.")
    parser.add_argument("--io_workers", type=int, default=0, help="Number of background threads used for image/mask writes.")
    add_gpu_argument(parser)
    return parser.parse_args()


def filter_by_split(samples: list, args: argparse.Namespace) -> list:
    if args.split == "all":
        return samples
    split_file = args.split_file
    if split_file is None:
        split_file = args.checkpoint.parent / "city_splits.json"
    if not split_file.exists():
        raise FileNotFoundError(f"Split file not found: {split_file}. Pass --split_file or use --split all.")
    with open(split_file, "r", encoding="utf-8") as f:
        splits = json.load(f)
    if args.split not in splits:
        raise KeyError(f"Split '{args.split}' not found in {split_file}")
    return filter_samples_by_city(samples, splits[args.split])


def synchronize_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def cuda_memory_stats(device: torch.device) -> dict[str, float | str]:
    if device.type != "cuda":
        return {}
    index = device.index if device.index is not None else torch.cuda.current_device()
    return {
        "cuda_device_index": index,
        "cuda_device_name": torch.cuda.get_device_name(index),
        "cuda_memory_allocated_mb": torch.cuda.memory_allocated(index) / (1024**2),
        "cuda_memory_reserved_mb": torch.cuda.memory_reserved(index) / (1024**2),
        "cuda_max_memory_allocated_mb": torch.cuda.max_memory_allocated(index) / (1024**2),
        "cuda_max_memory_reserved_mb": torch.cuda.max_memory_reserved(index) / (1024**2),
    }


def resolve_save_outputs(values: list[str]) -> set[str]:
    selected = set(values)
    if "none" in selected and len(selected) > 1:
        raise ValueError("--save_outputs none cannot be combined with other outputs.")
    if "none" in selected:
        return set()
    if "all" in selected:
        return {"input", "input_star", "raw", "projected", "label", "mask"}
    return selected


def wait_for_writes(futures: list[concurrent.futures.Future]) -> None:
    for future in futures:
        future.result()
    futures.clear()


def load_train_args(checkpoint: Path) -> dict | None:
    path = checkpoint.parent / "train_args.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class RasterSparseSupervisedUNetSampler:
    def __init__(self, checkpoint: Path, device: torch.device, dtype: str) -> None:
        self.device = device
        self.model_dtype = parse_dtype(dtype, device)
        self.model, self.model_config, self.checkpoint = load_model_from_checkpoint(
            checkpoint, device=device, dtype=self.model_dtype
        )
        self.data_channels = int(self.model_config["out_channels"])
        self.cond_channels = int(self.model_config["in_channels"])
        if self.cond_channels != 3:
            raise ValueError(f"Supervised C1 sampler expects 3 condition channels, got {self.cond_channels}")

    @torch.no_grad()
    def sample(self, condition: torch.Tensor) -> torch.Tensor:
        model_in = condition.to(device=self.device, dtype=self.model_dtype)
        timesteps = torch.zeros(model_in.shape[0], device=self.device, dtype=model_in.dtype)
        return self.model(model_in, timesteps).sample.float().clamp(-1.0, 1.0)


def main() -> None:
    args = parse_args()
    if args.png_compress_level < 0 or args.png_compress_level > 9:
        raise ValueError(f"--png_compress_level must be between 0 and 9, got {args.png_compress_level}")
    if args.io_workers < 0:
        raise ValueError(f"--io_workers must be non-negative, got {args.io_workers}")
    save_outputs = resolve_save_outputs(args.save_outputs)
    device = resolve_torch_device(args.device, args.gpu)

    samples = list_radiomapseer_samples(args.dataset_root, [args.gain_mode])
    samples = filter_by_split(samples, args)
    exclusions = load_sample_exclusion_file(args.exclude_file)
    samples, excluded_count = filter_excluded_samples(samples, exclusions)
    samples = select_samples_per_city(samples, args.samples_per_city, args.seed)
    end_index = None if args.num_samples < 0 else args.start_index + args.num_samples
    samples = samples[args.start_index:end_index]
    if not samples:
        raise RuntimeError("No samples selected.")

    dataset = RadioMapSeerFlowDataset(
        samples,
        image_size=args.image_size,
        data_channels=args.data_channels,
        heatmap_sigma=args.heatmap_sigma,
        third_channel=args.third_channel,
    )
    sampler = RasterSparseSupervisedUNetSampler(args.checkpoint, device=device, dtype=args.dtype)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    out_root = args.output_dir / args.gain_mode / count_tag(args.sampling_count)
    input_dir = out_root / "input"
    input_star_dir = out_root / "input_star"
    raw_dir = out_root / "raw"
    projected_dir = out_root / "projected"
    label_dir = out_root / "label"
    mask_dir = out_root / "masks"
    rows = []
    executor = (
        concurrent.futures.ThreadPoolExecutor(max_workers=args.io_workers)
        if args.io_workers > 0 and save_outputs
        else None
    )
    write_futures: list[concurrent.futures.Future] = []

    def save_later(fn, *fn_args) -> None:
        if executor is None:
            fn(*fn_args)
            return
        write_futures.append(executor.submit(fn, *fn_args))
        if len(write_futures) >= max(1, args.io_workers) * 32:
            wait_for_writes(write_futures)

    for idx in range(len(dataset)):
        item = dataset[idx]
        image = item["image"].unsqueeze(0).to(device)
        dense_condition = item["condition"].unsqueeze(0).to(device)
        building = dense_condition[:, :1]
        valid_np = building[0, 0].detach().float().cpu().numpy() <= 0.5

        mask_seed = stable_int_seed(args.seed, item["gain_path"], f"k={args.sampling_count}")
        noise_seed = stable_int_seed(args.seed, item["gain_path"], "measurement_noise")
        mask_np = make_exact_k_mask(args.image_size, args.image_size, args.sampling_count, mask_seed, valid_mask=valid_np)
        mask = mask_to_tensor(mask_np, device=device)
        measurement = build_measurement(image, mask, args.measurement_noise_std, noise_seed)
        sparse_gain = measurement[:, :1] * mask
        condition = torch.cat([building, sparse_gain, mask], dim=1).float()

        synchronize_if_cuda(device)
        t0 = time.perf_counter()
        raw = sampler.sample(condition)
        synchronize_if_cuda(device)
        elapsed = time.perf_counter() - t0
        projected = raw * (1.0 - mask) + measurement * mask

        frame = Path(item["gain_path"]).stem
        if {"input", "input_star"} & save_outputs:
            sparse_display = (measurement * mask + (-1.0) * (1.0 - mask)).detach().cpu()
            if "input" in save_outputs:
                save_later(save_tensor_image, sparse_display, input_dir / f"{frame}.png", args.png_compress_level)
            if "input_star" in save_outputs:
                save_later(
                    save_tensor_image_with_mask_stars,
                    sparse_display,
                    mask_np.copy(),
                    input_star_dir / f"{frame}.png",
                    (192, 0, 0),
                    7,
                    args.png_compress_level,
                )
        if "raw" in save_outputs:
            save_later(save_tensor_image, raw.detach().cpu(), raw_dir / f"{frame}.png", args.png_compress_level)
        if "projected" in save_outputs:
            save_later(save_tensor_image, projected.detach().cpu(), projected_dir / f"{frame}.png", args.png_compress_level)
        if "label" in save_outputs:
            save_later(save_tensor_image, image.detach().cpu(), label_dir / f"{frame}.png", args.png_compress_level)
        if "mask" in save_outputs:
            save_later(save_mask, mask_np.copy(), mask_dir / f"{frame}.npy")

        raw_np = tensor_to_float01(raw)
        projected_np = tensor_to_float01(projected)
        image_np = tensor_to_float01(image)
        measurement_np = tensor_to_float01(measurement)
        observed_np = (mask_np > 0.5) & valid_np
        unobserved_np = (mask_np <= 0.5) & valid_np

        metrics = {f"raw_{key}": value for key, value in compute_metrics(raw_np, image_np).items()}
        metrics.update({f"projected_{key}": value for key, value in compute_metrics(projected_np, image_np).items()})
        metrics.update(compute_masked_metrics(raw_np, image_np, observed_np, "raw_observed"))
        metrics.update(compute_masked_metrics(raw_np, image_np, unobserved_np, "raw_unobserved"))
        metrics.update(compute_masked_metrics(raw_np, measurement_np, observed_np, "raw_measurement"))
        metrics.update(compute_masked_metrics(projected_np, image_np, observed_np, "projected_observed"))
        metrics.update(compute_masked_metrics(projected_np, image_np, unobserved_np, "projected_unobserved"))
        metrics.update(compute_masked_metrics(projected_np, measurement_np, observed_np, "projected_measurement"))

        rows.append(
            {
                "frame": frame,
                "mode": item["mode"],
                "city_id": item["city_id"],
                "source_id": item["source_id"],
                "sampling_count": args.sampling_count,
                "valid_pixel_count": int(valid_np.sum()),
                "time_sec": elapsed,
                **cuda_memory_stats(device),
                **metrics,
            }
        )
        print(
            f"[{idx + 1}/{len(dataset)}] {frame} "
            f"raw_unobserved_RMSE={metrics['raw_unobserved_rmse']:.5f} "
            f"time={elapsed:.3f}s"
        )

    if executor is not None:
        wait_for_writes(write_futures)
        executor.shutdown()

    metric_keys = [*RECONSTRUCTION_SUMMARY_KEYS, "time_sec"]
    summary = summarize_metric_keys(rows, metric_keys)
    if rows:
        summary["total_time_sec"] = float(sum(float(row["time_sec"]) for row in rows))
    summary.update(cuda_memory_stats(device))
    summary.update(
        {
            "model_type": "raster_sparse_supervised_unet_c1",
            "gain_mode": args.gain_mode,
            "sampling_count": args.sampling_count,
            "checkpoint": str(args.checkpoint),
            "checkpoint_step": sampler.checkpoint.get("step"),
            "checkpoint_extra": sampler.checkpoint.get("extra", {}),
            "model_config": sampler.model_config,
            "train_args": load_train_args(args.checkpoint),
            "split": args.split,
            "split_file": str(args.split_file) if args.split_file is not None else None,
            "exclude_file": str(args.exclude_file) if args.exclude_file is not None else None,
            "excluded_count": excluded_count,
            "samples_per_city": args.samples_per_city,
            "num_samples": args.num_samples,
            "start_index": args.start_index,
            "seed": args.seed,
            "image_size": args.image_size,
            "data_channels": args.data_channels,
            "measurement_noise_std": args.measurement_noise_std,
            "save_outputs": sorted(save_outputs),
            "png_compress_level": args.png_compress_level,
            "io_workers": args.io_workers,
            "n_frames": len(rows),
        }
    )
    write_metrics_csv(rows, out_root / "metrics.csv")
    write_summary_json(summary, out_root / "summary.json")
    print(f"Saved results to {out_root}")


if __name__ == "__main__":
    main()
