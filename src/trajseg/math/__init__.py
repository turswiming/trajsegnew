"""Layer 1: Pure mathematical primitives (SE(3), ego-motion, voxelization, spatial neighbors).

No dependencies on configs, datasets, models, losses, or training frameworks.
"""

from .ego_motion import compute_ego_residuals, estimate_ego_motion_se3
from .neighborhood import (
    HAS_PYKEOPS,
    HAS_PYTORCH3D,
    ball_query_search,
    gather_neighbors,
    knn_search,
    radius_knn_batch,
    validate_knn_backend,
)
from .se3 import (
    apply_se3,
    hat,
    huber_loss_from_norm,
    optimize_se3_irls,
    optimize_se3_l2_batched,
    se3_exp,
    so3_exp,
    weighted_kabsch_se3,
)
from .voxelization import dynamic_scatter, dynamic_voxelize, unique_voxel_indices

__all__ = [
    "HAS_PYKEOPS",
    "HAS_PYTORCH3D",
    "apply_se3",
    "ball_query_search",
    "compute_ego_residuals",
    "dynamic_scatter",
    "dynamic_voxelize",
    "estimate_ego_motion_se3",
    "gather_neighbors",
    "hat",
    "huber_loss_from_norm",
    "knn_search",
    "optimize_se3_irls",
    "optimize_se3_l2_batched",
    "radius_knn_batch",
    "se3_exp",
    "so3_exp",
    "unique_voxel_indices",
    "validate_knn_backend",
    "weighted_kabsch_se3",
]
