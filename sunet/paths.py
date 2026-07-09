from __future__ import annotations

import os
from pathlib import Path


def _path_from_env(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, default)).expanduser()


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DATA_ROOT = _path_from_env("SUNET_DATA_ROOT", PROJECT_ROOT / "data")
DEFAULT_DATASET_ROOT = _path_from_env(
    "SUNET_DATASET_ROOT",
    DEFAULT_DATA_ROOT / "RadioMapSeer",
)
DEFAULT_ARTIFACT_ROOT = _path_from_env("SUNET_ARTIFACT_ROOT", PROJECT_ROOT / "artifacts")
DEFAULT_CHECKPOINT_ROOT = _path_from_env(
    "SUNET_CHECKPOINT_ROOT",
    DEFAULT_ARTIFACT_ROOT / "checkpoints",
)
DEFAULT_RESULT_ROOT = _path_from_env("SUNET_RESULT_ROOT", DEFAULT_ARTIFACT_ROOT / "results")

DEFAULT_SUPERVISED_UNET_CHECKPOINT_DIR = (
    DEFAULT_CHECKPOINT_ROOT / "radiomapseer_sparse_supervised_unet_dpm_c1"
)
DEFAULT_SUPERVISED_UNET_RESULT_ROOT = DEFAULT_RESULT_ROOT / "supervised_unet"
