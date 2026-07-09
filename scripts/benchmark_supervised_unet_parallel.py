#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import queue
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sunet.paths import DEFAULT_DATASET_ROOT, DEFAULT_RESULT_ROOT  # noqa: E402


SUMMARY_PREFIXES = [
    "raw_psnr",
    "raw_ssim",
    "raw_mse",
    "raw_nmse",
    "raw_rmse",
    "raw_mae",
    "raw_unobserved_psnr",
    "raw_unobserved_mse",
    "raw_unobserved_nmse",
    "raw_unobserved_rmse",
    "raw_unobserved_mae",
    "projected_psnr",
    "projected_ssim",
    "projected_mse",
    "projected_nmse",
    "projected_rmse",
    "projected_mae",
    "projected_unobserved_psnr",
    "projected_unobserved_mse",
    "projected_unobserved_nmse",
    "projected_unobserved_rmse",
    "projected_unobserved_mae",
    "time_sec",
]
SUMMARY_KEYS = [f"{key}_{stat}" for key in SUMMARY_PREFIXES for stat in ("mean", "std")] + [
    "total_time_sec",
    "cuda_device_index",
    "cuda_device_name",
    "cuda_max_memory_allocated_mb",
    "cuda_max_memory_reserved_mb",
]


def count_tag(value: int) -> str:
    return f"k_{value:04d}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run supervised C1 UNet sparse reconstruction benchmarks in parallel.")
    parser.add_argument("--dataset_root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_RESULT_ROOT / "c1_supervised_unet_parallel")
    parser.add_argument("--gain_modes", nargs="+", default=["DPM"])
    parser.add_argument("--split", choices=["all", "train", "val", "test"], default="test")
    parser.add_argument("--split_file", type=Path, default=None)
    parser.add_argument("--exclude_file", type=Path, default=None, help="Optional JSON blacklist for modes/cities/frames/samples to skip.")
    parser.add_argument("--sampling_counts", type=int, nargs="+", default=[5, 9, 25])
    parser.add_argument("--samples_per_city", type=int, default=0)
    parser.add_argument("--num_samples", type=int, default=-1)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--data_channels", type=int, choices=[1, 3], default=3)
    parser.add_argument("--heatmap_sigma", type=float, default=20.0)
    parser.add_argument("--third_channel", choices=["auto", "ones", "zeros", "cars"], default="auto")
    parser.add_argument("--measurement_noise_std", type=float, default=0.0)
    parser.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="fp16")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--gpus", type=int, nargs="+", required=True)
    parser.add_argument("--max_parallel", type=int, default=0)
    parser.add_argument(
        "--save_outputs",
        choices=["all", "none", "input", "input_star", "raw", "projected", "label", "mask"],
        nargs="+",
        default=["all"],
    )
    parser.add_argument("--png_compress_level", type=int, default=1)
    parser.add_argument("--io_workers", type=int, default=4)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    return parser.parse_args()


def write_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=True)


def load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_command(args: argparse.Namespace, split_file: Path, mode: str, k: int, gpu: int) -> list[str]:
    sample_script = Path(__file__).with_name("sample_supervised_unet.py")
    command = [
        str(args.python),
        str(sample_script),
        "--dataset_root",
        str(args.dataset_root),
        "--checkpoint",
        str(args.checkpoint),
        "--output_dir",
        str(args.output_dir / "supervised_unet"),
        "--gain_mode",
        mode,
        "--split",
        args.split,
        "--split_file",
        str(split_file),
        "--sampling_count",
        str(k),
        "--num_samples",
        str(args.num_samples),
        "--start_index",
        str(args.start_index),
        "--samples_per_city",
        str(args.samples_per_city),
        "--seed",
        str(args.seed),
        "--image_size",
        str(args.image_size),
        "--data_channels",
        str(args.data_channels),
        "--heatmap_sigma",
        str(args.heatmap_sigma),
        "--third_channel",
        args.third_channel,
        "--measurement_noise_std",
        str(args.measurement_noise_std),
        "--dtype",
        args.dtype,
        "--device",
        args.device,
        "-gpu",
        str(gpu),
        "--save_outputs",
        *args.save_outputs,
        "--png_compress_level",
        str(args.png_compress_level),
        "--io_workers",
        str(args.io_workers),
    ]
    return command


def run_task(args: argparse.Namespace, split_file: Path, mode: str, k: int, gpu_queue: queue.Queue[int]) -> dict[str, Any]:
    summary_path = args.output_dir / "supervised_unet" / mode / count_tag(k) / "summary.json"
    if args.skip_existing and summary_path.exists():
        summary = load_json(summary_path)
        return summary_row(summary, mode, k, "skipped", "")

    gpu = gpu_queue.get()
    log_path = args.output_dir / "logs" / f"{mode}_{count_tag(k)}_gpu{gpu}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = build_command(args, split_file, mode, k, gpu)
    try:
        with open(log_path, "w", encoding="utf-8") as log_file:
            log_file.write("Running: " + " ".join(command) + "\n")
            log_file.flush()
            subprocess.run(command, cwd=PROJECT_ROOT, stdout=log_file, stderr=subprocess.STDOUT, check=True)
        summary = load_json(summary_path)
        return summary_row(summary, mode, k, "done", str(log_path))
    finally:
        gpu_queue.put(gpu)


def summary_row(summary: dict[str, Any], mode: str, k: int, status: str, log_path: str) -> dict[str, Any]:
    row = {
        "status": status,
        "log_path": log_path,
        "family": "supervised_unet",
        "method": "raster_sparse_supervised_unet_c1",
        "gain_mode": mode,
        "sampling_count": k,
        "split": summary.get("split", ""),
        "samples_per_city": summary.get("samples_per_city", ""),
        "num_samples": summary.get("num_samples", ""),
        "n_frames": summary.get("n_frames", ""),
        "save_outputs": " ".join(summary.get("save_outputs", [])),
        "png_compress_level": summary.get("png_compress_level", ""),
        "io_workers": summary.get("io_workers", ""),
    }
    for key in SUMMARY_KEYS:
        row[key] = summary.get(key, "")
    return row


def write_summary_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    preferred = [
        "status",
        "family",
        "method",
        "gain_mode",
        "sampling_count",
        "split",
        "samples_per_city",
        "num_samples",
        "n_frames",
        "save_outputs",
        "png_compress_level",
        "io_workers",
        "log_path",
        "error",
    ]
    fields = preferred + sorted({key for row in rows for key in row} - set(preferred))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if args.max_parallel < 0:
        raise ValueError(f"--max_parallel must be non-negative, got {args.max_parallel}")
    max_parallel = args.max_parallel or len(args.gpus)
    if max_parallel > len(args.gpus):
        raise ValueError("--max_parallel cannot exceed the number of entries in --gpus")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    split_file = args.split_file or args.checkpoint.parent / "city_splits.json"
    protocol = {
        "dataset_root": str(args.dataset_root),
        "checkpoint": str(args.checkpoint),
        "output_dir": str(args.output_dir),
        "gain_modes": args.gain_modes,
        "split": args.split,
        "split_file": str(split_file),
        "sampling_counts": args.sampling_counts,
        "samples_per_city": args.samples_per_city,
        "num_samples": args.num_samples,
        "start_index": args.start_index,
        "seed": args.seed,
        "image_size": args.image_size,
        "data_channels": args.data_channels,
        "measurement_noise_std": args.measurement_noise_std,
        "dtype": args.dtype,
        "gpus": args.gpus,
        "max_parallel": max_parallel,
        "save_outputs": args.save_outputs,
        "png_compress_level": args.png_compress_level,
        "io_workers": args.io_workers,
        "skip_existing": args.skip_existing,
    }
    write_json(protocol, args.output_dir / "protocol.json")

    tasks = [(mode, k) for mode in args.gain_modes for k in args.sampling_counts]
    gpu_queue: queue.Queue[int] = queue.Queue()
    for gpu in args.gpus:
        gpu_queue.put(gpu)

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_parallel) as executor:
        future_to_task = {
            executor.submit(run_task, args, split_file, mode, k, gpu_queue): (mode, k)
            for mode, k in tasks
        }
        for future in as_completed(future_to_task):
            mode, k = future_to_task[future]
            try:
                row = future.result()
            except Exception as exc:
                row = {
                    "status": "failed",
                    "log_path": "",
                    "family": "supervised_unet",
                    "method": "raster_sparse_supervised_unet_c1",
                    "gain_mode": mode,
                    "sampling_count": k,
                    "error": repr(exc),
                }
                rows.append(row)
                write_summary_csv(rows, args.output_dir / "benchmark_summary.csv")
                raise
            rows.append(row)
            write_summary_csv(rows, args.output_dir / "benchmark_summary.csv")
            print(f"[{row['status']}] {mode} {count_tag(k)} log={row['log_path']}", flush=True)

    print(f"Saved benchmark summary to {args.output_dir / 'benchmark_summary.csv'}")


if __name__ == "__main__":
    main()
