"""Multi-step SE(3) rigid trajectory consistency loss for self-supervised 3D segmentation."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from torch import Tensor

from trajseg.losses.flow_smooth import FlowSmoothLoss


class TrajectoryLoss3D(nn.Module):
    """Multi-step SE(3) rigid-body consistency loss over multi-frame 3D point trajectories.

    Replaces the legacy 2D-inspired `BinaryMaskSTE + per-slot SVD` low-rank penalty
    (which suffered from affine relaxation, zero-singular-value NaN gradients, and
    fragmentation shortcuts) with strict 6-DoF SE(3) Huber IRLS alignment evaluated
    across multiple future horizons `t in steps` with exponential decay `step_decay`.
    """

    def __init__(
        self,
        steps: Sequence[int] = (2, 4),
        step_decay: float = 0.7,
        downsample_ratio: int = 4,
        irls_iters: int = 3,
        huber_delta: float = 0.12,
        damping: float = 1e-3,
        ego_irls_iters: int = 4,
        ego_motion_threshold: float = 0.05,
        background_sample_weight: float = 0.15,
        foreground_boost: float = 4.0,
        differentiable_gn_step: bool = False,
    ) -> None:
        super().__init__()
        self.steps = tuple(int(s) for s in steps)
        self.step_decay = float(step_decay)
        # Entropy regularization is handled once by the primary FlowSmoothLoss.
        self.se3_loss = FlowSmoothLoss(
            downsample_ratio=downsample_ratio,
            irls_iters=irls_iters,
            huber_delta=huber_delta,
            damping=damping,
            ego_irls_iters=ego_irls_iters,
            ego_motion_threshold=ego_motion_threshold,
            background_sample_weight=background_sample_weight,
            foreground_boost=foreground_boost,
            slot_entropy_weight=0.0,
            differentiable_gn_step=differentiable_gn_step,
        )

    def forward(
        self,
        point_positions: Sequence[Tensor],
        masks: Sequence[Tensor],
        multi_flows: Sequence[Tensor],
        valid_masks: Sequence[Tensor] | None = None,
    ) -> Tensor:
        """Evaluate horizon-weighted SE(3) rigid alignment across multi-step displacements.

        Args:
            point_positions: List of `[N_b, 3]` base-frame point clouds (`step 0`).
            masks: List of `[K, N_b]` predicted slot probability masks.
            multi_flows: List of `[S, N_b, 3]` displacements `p(t_s) - p(0)` per sample.
            valid_masks: Optional list of `[N_b]` boolean in-range voxel masks.
        """
        if not point_positions or not masks or not multi_flows:
            return torch.tensor(0.0)

        device = masks[0].device
        num_horizons = min(int(mf.shape[0]) for mf in multi_flows if mf.ndim == 3)
        if num_horizons <= 0:
            return torch.tensor(0.0, device=device)

        total_loss = torch.tensor(0.0, device=device)
        weight_sum = 0.0
        for h_idx in range(num_horizons):
            w = self.step_decay**h_idx
            horizon_flows = [mf[h_idx] for mf in multi_flows]
            horizon_loss = self.se3_loss(
                point_positions=point_positions,
                masks=masks,
                flows=horizon_flows,
                valid_masks=valid_masks,
            )
            total_loss = total_loss + w * horizon_loss
            weight_sum += w

        return total_loss / max(weight_sum, 1e-8)
