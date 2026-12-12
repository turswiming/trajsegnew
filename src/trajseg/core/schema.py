"""Layer 2: Strongly-typed SSOT configuration schema with eager validation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "default.yaml"


@dataclass
class DataConfig:
    train_dir: str = "data/av2_seg/seg_train"
    val_dir: str = "data/av2_seg/seg_val"
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    num_segments: int = 32
    point_cloud_range: list[float] = field(
        default_factory=lambda: [-51.2, -51.2, -3.0, 51.2, 51.2, 4.2]
    )
    train_split_quadrants: bool = False
    val_split_quadrants: bool = False
    file_grouped_shuffle: bool = True
    file_group_size: int = 4

    def validate(self) -> None:
        if len(self.point_cloud_range) != 6:
            raise ValueError(f"data.point_cloud_range must have 6 floats, got {self.point_cloud_range}")
        for axis in range(3):
            if self.point_cloud_range[axis + 3] <= self.point_cloud_range[axis]:
                raise ValueError(
                    f"data.point_cloud_range max must exceed min on axis {axis}: {self.point_cloud_range}"
                )
        if self.num_segments < 2:
            raise ValueError(f"data.num_segments must be >= 2, got {self.num_segments}")
        if self.file_group_size < 1:
            raise ValueError(f"data.file_group_size must be >= 1, got {self.file_group_size}")


@dataclass
class ModelConfig:
    type: str = "deltaflow_seg"
    backbone: str = "spconv"
    query_level: str = "voxel"
    voxel_size: list[float] = field(default_factory=lambda: [0.2, 0.2, 0.2])
    planes: list[int] = field(default_factory=lambda: [16, 32, 64, 128, 256, 256, 128, 64, 32, 16])
    num_layer: list[int] = field(default_factory=lambda: [2, 2, 2, 2, 2, 2, 2, 2, 2])
    transformer_embed_dim: int = 256
    n_transformer_layer: int = 2
    transformer_n_head: int = 8
    input_pos_enc: bool = True
    mask_temperature: float = 0.07

    def validate(self) -> None:
        if self.type != "deltaflow_seg":
            raise ValueError(f"Unsupported model.type '{self.type}'. Expected 'deltaflow_seg'.")
        if self.backbone not in {"spconv", "fallback"}:
            raise ValueError(
                f"Unknown model.backbone '{self.backbone}'. Expected 'spconv' or 'fallback'."
            )
        if self.query_level not in {"voxel", "point"}:
            raise ValueError(
                f"Unknown model.query_level '{self.query_level}'. Expected 'voxel' or 'point'."
            )
        if len(self.voxel_size) != 3 or any(v <= 0 for v in self.voxel_size):
            raise ValueError(f"model.voxel_size must be 3 positive floats, got {self.voxel_size}")
        if self.backbone == "spconv" and (len(self.planes) < 9 or len(self.num_layer) < 8):
            raise ValueError(
                f"MinkUNet requires >=9 planes and >=8 num_layer entries, got {len(self.planes)} and {len(self.num_layer)}."
            )
        if self.transformer_embed_dim % self.transformer_n_head != 0:
            raise ValueError(
                f"model.transformer_embed_dim ({self.transformer_embed_dim}) must be divisible by transformer_n_head ({self.transformer_n_head})."
            )
        if self.mask_temperature <= 0:
            raise ValueError(f"model.mask_temperature must be > 0, got {self.mask_temperature}")


@dataclass
class FlowSmoothConfig:
    downsample_ratio: int = 4
    irls_iters: int = 3
    huber_delta: float = 0.08
    damping: float = 1e-3
    ego_irls_iters: int = 4
    ego_motion_threshold: float = 0.05
    background_sample_weight: float = 0.15
    foreground_boost: float = 4.0
    slot_entropy_weight: float = 0.02
    min_effective_slots: float = 2.0
    differentiable_gn_step: bool = False


@dataclass
class NeighborLossConfig:
    k: int = 8
    radius: float = 0.3
    loss_norm: int = 1


@dataclass
class PointSmoothConfig:
    warmup_start_step: int = 500
    warmup_end_step: int = 2500
    knn_backend: str = "keops"
    max_points: int | None = None
    w_knn: float = 3.0
    w_ball_q: float = 1.0
    knn_loss_params: NeighborLossConfig = field(
        default_factory=lambda: NeighborLossConfig(k=8, radius=0.3, loss_norm=1)
    )
    ball_q_loss_params: NeighborLossConfig = field(
        default_factory=lambda: NeighborLossConfig(k=16, radius=0.6, loss_norm=1)
    )

    def validate(self) -> None:
        if self.knn_backend not in {"keops", "chunked", "pytorch3d"}:
            raise ValueError(
                f"Unknown loss.point_smooth.knn_backend '{self.knn_backend}'. "
                "Expected 'keops', 'chunked', or 'pytorch3d'."
            )


@dataclass
class TrajectoryConfig:
    steps: list[int] = field(default_factory=lambda: [2, 4])
    step_decay: float = 0.7
    downsample_ratio: int = 4
    irls_iters: int = 3
    huber_delta: float = 0.12
    damping: float = 1e-3
    ego_irls_iters: int = 4
    ego_motion_threshold: float = 0.05
    background_sample_weight: float = 0.15
    foreground_boost: float = 4.0
    differentiable_gn_step: bool = False


@dataclass
class LossConfig:
    loss_level: str = "voxel"
    flow_smooth_weight: float = 1.0
    point_smooth_weight: float = 0.2
    trajectory_weight: float = 0.0
    flow_smooth: FlowSmoothConfig = field(default_factory=FlowSmoothConfig)
    point_smooth: PointSmoothConfig = field(default_factory=PointSmoothConfig)
    trajectory: TrajectoryConfig = field(default_factory=TrajectoryConfig)

    def validate(self) -> None:
        if self.loss_level not in {"voxel", "point"}:
            raise ValueError(
                f"Unknown loss.loss_level '{self.loss_level}'. Expected 'voxel' or 'point'."
            )
        self.point_smooth.validate()


@dataclass
class LRSchedulerConfig:
    type: str = "cosine_warmup"
    warmup_steps: int = 500
    warmup_epochs: float = 0.0
    min_lr_ratio: float = 1e-2

    def validate(self) -> None:
        if self.type not in {"cosine_warmup", "none"}:
            raise ValueError(
                f"Unsupported training.lr_scheduler.type '{self.type}'. Expected 'cosine_warmup' or 'none'."
            )


@dataclass
class TrainingConfig:
    batch_size: int = 8
    val_batch_size: int = 4
    precision: str = "bf16-mixed"
    num_epochs: int = 30
    learning_rate: float = 6e-5
    weight_decay: float = 1e-4
    num_workers: int = 4
    gradient_clip_val: float = 1.0
    gradient_accumulation_steps: int = 1
    val_check_interval: float = 0.25
    val_max_batches: int = 100
    resume_checkpoint: str | None = None
    lr_scheduler: LRSchedulerConfig = field(default_factory=LRSchedulerConfig)

    def validate(self) -> None:
        if self.precision not in {"bf16-mixed", "16-mixed", "32-true"}:
            raise ValueError(
                f"Unsupported training.precision '{self.precision}'. Expected 'bf16-mixed', '16-mixed', or '32-true'."
            )
        if self.batch_size < 1 or self.val_batch_size < 1:
            raise ValueError("batch_size and val_batch_size must be >= 1.")
        self.lr_scheduler.validate()


@dataclass
class PathsConfig:
    log_dir: str = "logs"
    checkpoint_dir: str = "checkpoints"


@dataclass
class ExperimentConfig:
    seed: int = 42
    device: str = "cuda"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)

    def validate(self) -> None:
        if self.device not in {"cuda", "cpu"}:
            raise ValueError(f"Unsupported device '{self.device}'. Expected 'cuda' or 'cpu'.")
        self.data.validate()
        self.model.validate()
        self.training.validate()
        self.loss.validate()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_yaml(self) -> str:
        return OmegaConf.to_yaml(OmegaConf.structured(self))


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


def resolve_accelerator(device: str) -> str:
    """Strictly validate requested accelerator without silent GPU->CPU fallback."""
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Config specifies device='cuda', but CUDA is not available.")
        return "gpu"
    if device == "cpu":
        return "cpu"
    raise ValueError(f"Unsupported device '{device}'. Expected 'cuda' or 'cpu'.")


def load_config(
    config_path: str | Path | None = None,
    overrides: Sequence[str] | None = None,
) -> ExperimentConfig:
    """Load default config into a strictly validated typed `ExperimentConfig` dataclass."""
    schema_cfg = OmegaConf.structured(ExperimentConfig)
    base_yaml = OmegaConf.load(DEFAULT_CONFIG_PATH)
    merged = OmegaConf.merge(schema_cfg, base_yaml)
    if config_path is not None:
        user_path = Path(config_path)
        if user_path.resolve() != DEFAULT_CONFIG_PATH.resolve():
            merged = OmegaConf.merge(merged, OmegaConf.load(user_path))
    if overrides:
        merged = OmegaConf.merge(merged, OmegaConf.from_dotlist(list(overrides)))

    cfg = OmegaConf.to_object(merged)
    assert isinstance(cfg, ExperimentConfig)
    cfg.validate()
    return cfg
