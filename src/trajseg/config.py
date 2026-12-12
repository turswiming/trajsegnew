"""Configuration loading and validation (Single Source of Truth)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def compute_grid_size(
    point_cloud_range: Sequence[float],
    voxel_size: Sequence[float],
) -> list[int]:
    """Derive voxel grid dimensions [nx, ny, nz] from spatial bounds and voxel size."""
    if len(point_cloud_range) != 6:
        raise ValueError(f"Expected 6 bounds in point_cloud_range, got {point_cloud_range}")
    if len(voxel_size) != 3:
        raise ValueError(f"Expected 3 values in voxel_size, got {voxel_size}")
    return [
        max(1, int(math.ceil((point_cloud_range[i + 3] - point_cloud_range[i]) / voxel_size[i])))
        for i in range(3)
    ]


def load_config(
    config_path: str | Path | None = None,
    overrides: Sequence[str] | None = None,
) -> DictConfig:
    """Load default config, merge optional user YAML, and apply CLI dotlist overrides."""
    base_cfg = OmegaConf.load(DEFAULT_CONFIG_PATH)
    if config_path is not None:
        user_path = Path(config_path)
        if user_path.resolve() != DEFAULT_CONFIG_PATH.resolve():
            user_cfg = OmegaConf.load(user_path)
            base_cfg = OmegaConf.merge(base_cfg, user_cfg)
    if overrides:
        cli_cfg = OmegaConf.from_dotlist(list(overrides))
        base_cfg = OmegaConf.merge(base_cfg, cli_cfg)
    return base_cfg
