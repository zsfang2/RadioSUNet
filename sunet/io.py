from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw


def tensor_to_uint8_image(tensor: torch.Tensor) -> np.ndarray:
    tensor = tensor.detach().float().cpu()
    if tensor.dim() == 4:
        tensor = tensor[0]
    if tensor.shape[0] == 1:
        arr = tensor[0].numpy()
        arr = (arr + 1.0) * 0.5
        return np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    arr = tensor[:3].permute(1, 2, 0).numpy()
    arr = (arr + 1.0) * 0.5
    return np.clip(arr * 255.0, 0, 255).astype(np.uint8)


def tensor_to_float01(tensor: torch.Tensor) -> np.ndarray:
    arr = tensor_to_uint8_image(tensor).astype(np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    return arr



def _star_points(cx: float, cy: float, outer_radius: float, inner_radius: float) -> list[tuple[float, float]]:
    points = []
    for index in range(10):
        angle = -math.pi / 2.0 + index * math.pi / 5.0
        radius = outer_radius if index % 2 == 0 else inner_radius
        points.append((cx + radius * math.cos(angle), cy + radius * math.sin(angle)))
    return points


def save_tensor_image_with_mask_stars(
    tensor: torch.Tensor,
    mask: np.ndarray,
    path: Path,
    color: tuple[int, int, int] = (192, 0, 0),
    radius: int = 7,
    compress_level: int = 1,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = tensor_to_uint8_image(tensor)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    image = Image.fromarray(arr).convert("RGB")
    draw = ImageDraw.Draw(image)

    mask_arr = np.asarray(mask)
    if mask_arr.ndim == 4:
        mask_arr = mask_arr[0, 0]
    elif mask_arr.ndim == 3:
        mask_arr = mask_arr[0]
    for y, x in np.argwhere(mask_arr > 0.5):
        draw.polygon(_star_points(float(x), float(y), float(radius), float(radius) * 0.45), fill=color)
    image.save(path, compress_level=compress_level)


def save_tensor_image(tensor: torch.Tensor, path: Path, compress_level: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = tensor_to_uint8_image(tensor)
    Image.fromarray(arr).save(path, compress_level=compress_level)


def save_mask(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, mask.astype(np.float32))
