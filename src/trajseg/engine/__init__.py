"""Layer 4: Training orchestration, datasets, callbacks, and dependency injection factory."""

from .callbacks import MaskHealthCallback, PerfMonitorCallback
from .data import (
    DEFAULT_POINT_CLOUD_RANGE,
    FileGroupedShuffleSampler,
    H5HandleCache,
    SegmentationDataModule,
    SegTrainDataset,
    SegValDataset,
    SyntheticRigidSceneDataset,
    collate_point_batch,
)
from .factory import (
    build_datamodule,
    build_loss_composer,
    build_model,
    build_task,
    build_trainer,
)
from .lightning_task import SegmentationTask
from .logging import setup_logger

__all__ = [
    "DEFAULT_POINT_CLOUD_RANGE",
    "FileGroupedShuffleSampler",
    "H5HandleCache",
    "MaskHealthCallback",
    "PerfMonitorCallback",
    "SegTrainDataset",
    "SegValDataset",
    "SegmentationDataModule",
    "SegmentationTask",
    "SyntheticRigidSceneDataset",
    "build_datamodule",
    "build_loss_composer",
    "build_model",
    "build_task",
    "build_trainer",
    "collate_point_batch",
    "setup_logger",
]
