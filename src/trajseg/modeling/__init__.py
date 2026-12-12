"""Layer 3: Pure PyTorch models, losses, and evaluation metrics (zero Lightning/IO)."""

from .backbones import HAS_SPCONV, FallbackVoxelBackbone, MinkUNet, build_voxel_backbone
from .heads import MaskFormerHead
from .losses import FlowSmoothLoss, LossComposer, PointSmoothLoss, TrajectoryLoss3D
from .metrics import (
    OGCEvalAccumulator,
    calculate_miou,
    calculate_miou_breakdown,
    calculate_ogc_ap,
    calculate_ogc_pq_f1,
    compute_acc_relax,
    compute_acc_strict,
    compute_epe,
    eval_ogc_panoptic_frame,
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
    "OGCEvalAccumulator",
    "PointSmoothLoss",
    "TrajectoryLoss3D",
    "build_voxel_backbone",
    "calculate_miou",
    "calculate_miou_breakdown",
    "calculate_ogc_ap",
    "calculate_ogc_pq_f1",
    "compute_acc_relax",
    "compute_acc_strict",
    "compute_epe",
    "eval_ogc_panoptic_frame",
    "evaluate_batch_miou",
]
