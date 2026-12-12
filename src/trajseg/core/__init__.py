"""Layer 2: Core data structures and strongly-typed configuration schema."""

from .schema import (
    DEFAULT_CONFIG_PATH,
    DataConfig,
    EvalConfig,
    ExperimentConfig,
    FlowSmoothConfig,
    LossConfig,
    LRSchedulerConfig,
    ModelConfig,
    NeighborLossConfig,
    PathsConfig,
    PointSmoothConfig,
    TrainingConfig,
    TrajectoryConfig,
    compute_grid_size,
    load_config,
    resolve_accelerator,
)
from .types import LossOutput, PointBatch, SegPrediction

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "DataConfig",
    "EvalConfig",
    "ExperimentConfig",
    "FlowSmoothConfig",
    "LRSchedulerConfig",
    "LossConfig",
    "LossOutput",
    "ModelConfig",
    "NeighborLossConfig",
    "PathsConfig",
    "PointBatch",
    "PointSmoothConfig",
    "SegPrediction",
    "TrainingConfig",
    "TrajectoryConfig",
    "compute_grid_size",
    "load_config",
    "resolve_accelerator",
]
