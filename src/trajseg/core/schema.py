"""Layer 2: Strongly-typed SSOT configuration schema (zero duplicate defaults in Python).

Every hyperparameter field defaults to `omegaconf.MISSING` so `configs/default.yaml`
is the sole source of truth for default values.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from omegaconf import MISSING, OmegaConf

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "default.yaml"


@dataclass
class AugmentConfig:
    enabled: bool = MISSING
    flip_xy: bool = MISSING
    flip_y: bool = MISSING
    rot_z_deg: float = MISSING
    scale_jitter: float = MISSING
    trans_xy: float = MISSING
    trans_z: float = MISSING

    def validate(self) -> None:
        if self.rot_z_deg < 0.0 or self.rot_z_deg > 180.0:
            raise ValueError(f"data.augment.rot_z_deg must be in [0, 180], got {self.rot_z_deg}")
        if self.scale_jitter < 0.0 or self.scale_jitter >= 0.5:
            raise ValueError(
                f"data.augment.scale_jitter must be in [0, 0.5), got {self.scale_jitter}"
            )
        if self.trans_xy < 0.0 or self.trans_z < 0.0:
            raise ValueError("data.augment.trans_xy and trans_z must be >= 0.")


@dataclass
class DataConfig:
    train_dir: str = MISSING
    val_dir: str = MISSING
    max_train_samples: int | None = MISSING
    max_val_samples: int | None = MISSING
    num_segments: int = MISSING
    point_cloud_range: list[float] = MISSING
    h5_cache_size: int = MISSING
    remove_ground: bool = MISSING
    ground_sensor_height: float = MISSING
    augment: AugmentConfig = field(default_factory=AugmentConfig)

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
        if self.h5_cache_size < 1:
            raise ValueError(f"data.h5_cache_size must be >= 1, got {self.h5_cache_size}")
        if self.ground_sensor_height <= 0.0:
            raise ValueError(
                f"data.ground_sensor_height must be > 0, got {self.ground_sensor_height}"
            )
        self.augment.validate()


@dataclass
class ModelConfig:
    type: str = MISSING
    backbone: str = MISSING
    query_level: str = MISSING
    head_type: str = MISSING
    query_init: str = MISSING
    masked_attention: bool = MISSING
    mask_head_type: str = MISSING
    voxel_size: list[float] = MISSING
    planes: list[int] = MISSING
    num_layer: list[int] = MISSING
    transformer_embed_dim: int = MISSING
    n_transformer_layer: int = MISSING
    transformer_n_head: int = MISSING
    input_pos_enc: bool = MISSING
    mask_temperature: float = MISSING
    mask_embed_dim: int | None = MISSING
    vfe_mode: str = MISSING
    vfe_layers: int = MISSING
    bottleneck_attn: bool = MISSING

    def validate(self) -> None:
        if self.type != "deltaflow_seg":
            raise ValueError(f"Unsupported model.type '{self.type}'. Expected 'deltaflow_seg'.")
        if self.backbone not in {"spconv", "ptv3", "fallback"}:
            raise ValueError(
                f"Unknown model.backbone '{self.backbone}'. Expected 'spconv', 'ptv3', or 'fallback'."
            )
        if self.query_level not in {"voxel", "point"}:
            raise ValueError(
                f"Unknown model.query_level '{self.query_level}'. Expected 'voxel' or 'point'."
            )
        if self.head_type not in {"mask3d", "maskformer"}:
            raise ValueError(
                f"Unknown model.head_type '{self.head_type}'. Expected 'mask3d' or 'maskformer'."
            )
        if self.query_init not in {"fps", "learned"}:
            raise ValueError(
                f"Unknown model.query_init '{self.query_init}'. Expected 'fps' or 'learned'."
            )
        if self.mask_head_type not in {"cosine_bias", "dot", "cosine"}:
            raise ValueError(
                f"Unknown model.mask_head_type '{self.mask_head_type}'. "
                "Expected 'cosine_bias', 'dot', or 'cosine'."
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
        if self.mask_embed_dim is not None and self.mask_embed_dim < 4:
            raise ValueError(f"model.mask_embed_dim must be >= 4, got {self.mask_embed_dim}")
        if self.vfe_mode not in {"mean", "max", "max_mean"}:
            raise ValueError(
                f"Unknown model.vfe_mode '{self.vfe_mode}'. Expected 'mean', 'max', or 'max_mean'."
            )
        if self.vfe_layers < 1 or self.vfe_layers > 4:
            raise ValueError(f"model.vfe_layers must be in [1, 4], got {self.vfe_layers}")


@dataclass
class FlowSmoothConfig:
    max_flow_norm: float = MISSING
    composite_residual: bool = MISSING
    downsample_ratio: int = MISSING
    damping: float = MISSING
    differentiable_gn_step: bool = MISSING


@dataclass
class NeighborLossConfig:
    k: int = MISSING
    radius: float = MISSING
    loss_norm: int = MISSING


@dataclass
class PointSmoothConfig:
    warmup_start_step: int = MISSING
    warmup_end_step: int = MISSING
    knn_backend: str = MISSING
    max_points: int | None = MISSING
    w_knn: float = MISSING
    w_ball_q: float = MISSING
    knn_loss_params: NeighborLossConfig = field(default_factory=NeighborLossConfig)
    ball_q_loss_params: NeighborLossConfig = field(default_factory=NeighborLossConfig)
    surface_aware: bool = False
    surface_normal_cos: float = 0.82
    surface_planarity_thresh: float = 0.25
    surface_sparse_radius: float = 0.45
    surface_concavity_thresh: float = 0.12
    surface_repulsion_weight: float = 0.0

    def validate(self) -> None:
        if self.knn_backend not in {"spatial_hash", "keops", "chunked", "pytorch3d"}:
            raise ValueError(
                f"Unknown loss.point_smooth.knn_backend '{self.knn_backend}'. "
                "Expected 'spatial_hash', 'keops', 'chunked', or 'pytorch3d'."
            )


@dataclass
class TrajectoryConfig:
    steps: list[int] = MISSING
    step_decay: float = MISSING
    max_flow_norm: float = MISSING
    composite_residual: bool = MISSING
    downsample_ratio: int = MISSING
    damping: float = MISSING
    differentiable_gn_step: bool = MISSING


@dataclass
class SupervisedConfig:
    min_points: int = 100
    point_ce_weight: float = 0.8
    dice_weight: float = 0.0
    aux_weight: float = 0.5
    unmatched_mass_weight: float = 0.10
    unmatched_warmup_steps: int = 1500


@dataclass
class LossConfig:
    loss_level: str = MISSING
    flow_smooth_weight: float = MISSING
    point_smooth_weight: float = MISSING
    trajectory_weight: float = MISSING
    supervised_weight: float = 0.0
    flow_smooth: FlowSmoothConfig = field(default_factory=FlowSmoothConfig)
    point_smooth: PointSmoothConfig = field(default_factory=PointSmoothConfig)
    trajectory: TrajectoryConfig = field(default_factory=TrajectoryConfig)
    supervised: SupervisedConfig = field(default_factory=SupervisedConfig)

    def validate(self) -> None:
        if self.loss_level not in {"voxel", "point"}:
            raise ValueError(
                f"Unknown loss.loss_level '{self.loss_level}'. Expected 'voxel' or 'point'."
            )
        if (
            self.flow_smooth_weight <= 0.0
            and self.trajectory_weight <= 0.0
            and self.supervised_weight <= 0.0
        ):
            if self.point_smooth_weight <= 0.0:
                raise ValueError(
                    "At least one of flow_smooth_weight, point_smooth_weight, trajectory_weight, or supervised_weight must be > 0."
                )
            if self.point_smooth.warmup_start_step > 0:
                raise ValueError(
                    "loss.point_smooth.warmup_start_step must be 0 when flow_smooth_weight == 0 "
                    "and trajectory_weight == 0; otherwise step 0 has zero active loss."
                )
        self.point_smooth.validate()


@dataclass
class EvalConfig:
    min_instance_points: int = MISSING
    moving_threshold: float = MISSING
    ego_irls_iters: int = MISSING
    ego_damping: float = MISSING
    ego_downsample_ratio: int = MISSING


@dataclass
class LRSchedulerConfig:
    type: str = MISSING
    warmup_steps: int = MISSING
    warmup_epochs: float = MISSING
    min_lr_ratio: float = MISSING

    def validate(self) -> None:
        if self.type not in {"cosine_warmup", "none"}:
            raise ValueError(
                f"Unsupported training.lr_scheduler.type '{self.type}'. Expected 'cosine_warmup' or 'none'."
            )


@dataclass
class TrainingConfig:
    batch_size: int = MISSING
    val_batch_size: int = MISSING
    precision: str = MISSING
    num_epochs: int = MISSING
    learning_rate: float = MISSING
    weight_decay: float = MISSING
    num_workers: int = MISSING
    gradient_clip_val: float = MISSING
    gradient_accumulation_steps: int = MISSING
    val_check_interval: float = MISSING
    val_max_batches: int = MISSING
    log_every_n_steps: int = MISSING
    save_top_k: int = MISSING
    max_steps: int = -1
    init_checkpoint: str | None = None
    resume_checkpoint: str | None = MISSING
    lr_scheduler: LRSchedulerConfig = field(default_factory=LRSchedulerConfig)

    def validate(self) -> None:
        if self.precision not in {"bf16-mixed", "16-mixed", "32-true"}:
            raise ValueError(
                f"Unsupported training.precision '{self.precision}'. Expected 'bf16-mixed', '16-mixed', or '32-true'."
            )
        if self.batch_size < 1 or self.val_batch_size < 1:
            raise ValueError("batch_size and val_batch_size must be >= 1.")
        if self.log_every_n_steps < 1 or self.save_top_k < 1:
            raise ValueError("log_every_n_steps and save_top_k must be >= 1.")
        self.lr_scheduler.validate()


@dataclass
class PathsConfig:
    log_dir: str = MISSING
    checkpoint_dir: str = MISSING


@dataclass
class ExperimentConfig:
    seed: int = MISSING
    device: str = MISSING
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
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


def load_config_from_dict(
    base_dict: dict[str, Any],
    *,
    config_path: str | Path | None = None,
    overrides: Sequence[str] | None = None,
) -> ExperimentConfig:
    """Restore a typed `ExperimentConfig` from a saved checkpoint dict, applying explicit overrides."""
    schema_cfg = OmegaConf.structured(ExperimentConfig)
    # Use default.yaml only as fallback for newly added keys absent from older checkpoints,
    # while preserving every key saved in `base_dict` (e.g. num_segments, voxel_size, planes).
    default_yaml = OmegaConf.load(DEFAULT_CONFIG_PATH)
    clean_base = {k: v for k, v in base_dict.items()}
    # Drop any legacy keys removed from ExperimentConfig schema cleanly
    schema_dict = OmegaConf.to_container(schema_cfg, resolve=False)

    def _prune_unknown(src: Any, tmpl: Any) -> Any:
        if isinstance(src, dict) and isinstance(tmpl, dict):
            return {k: _prune_unknown(v, tmpl[k]) for k, v in src.items() if k in tmpl}
        return src

    pruned_base = _prune_unknown(clean_base, schema_dict)
    merged = OmegaConf.merge(schema_cfg, default_yaml, OmegaConf.create(pruned_base))
    if config_path is not None:
        merged = OmegaConf.merge(merged, OmegaConf.load(Path(config_path)))
    if overrides:
        merged = OmegaConf.merge(merged, OmegaConf.from_dotlist(list(overrides)))

    missing_keys = OmegaConf.missing_keys(merged)
    if missing_keys:
        raise ValueError(f"Missing mandatory config keys: {sorted(missing_keys)}")

    cfg = OmegaConf.to_object(merged)
    assert isinstance(cfg, ExperimentConfig)
    cfg.validate()
    return cfg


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

    # Fail fast if any field in the schema is still MISSING
    missing_keys = OmegaConf.missing_keys(merged)
    if missing_keys:
        raise ValueError(f"Missing mandatory config keys: {sorted(missing_keys)}")

    cfg = OmegaConf.to_object(merged)
    assert isinstance(cfg, ExperimentConfig)
    cfg.validate()
    return cfg
