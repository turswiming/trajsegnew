"""Layer 3: Pure PyTorch models, losses, and evaluation metrics (zero Lightning/IO)."""

from .backbones import HAS_SPCONV, FallbackVoxelBackbone, MinkUNet, build_voxel_backbone
from .heads import MaskFormerHead
from .losses import FlowSmoothLoss, LossComposer, PointSmoothLoss, TrajectoryLoss3D
from .metrics import (
    calculate_miou,
    calculate_miou_breakdown,
    compute_acc_relax,
    compute_acc_strict,
    compute_epe,
    evaluate_batch_miou,
)
from .segmentor import DeltaFlowSeg

__all__ = [
    "HAS_SPCONV",
    "DeltaFlowSeg",
    "FallbackVoxelBackbone",
    "FlowSmoothLoss",
    "LossComposer",
    "MaskFormerHead",
    "MinkUNet",
    "PointSmoothLoss",
    "TrajectoryLoss3D",
    "build_voxel_backbone",
    "calculate_miou",
    "calculate_miou_breakdown",
    "compute_acc_relax",
    "compute_acc_strict",
    "compute_epe",
    "evaluate_batch_miou",
]
