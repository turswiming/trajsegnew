"""Multi-step SE(3) rigid trajectory consistency loss."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from torch import Tensor

from trajseg.modeling.losses.flow_smooth import FlowSmoothLoss


class TrajectoryLoss3D(nn.Module):
    """Multi-step SE(3) rigid-body consistency loss over multi-frame 3D point trajectories."""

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
        ego_motion_temperature: float = 0.02,
        background_sample_weight: float = 0.15,
        foreground_boost: float = 4.0,
        differentiable_gn_step: bool = False,
    ) -> None:
        super().__init__()
        self.steps = tuple(int(s) for s in steps)
        self.step_decay = float(step_decay)
        self.se3_loss = FlowSmoothLoss(
            downsample_ratio=downsample_ratio,
            irls_iters=irls_iters,
            huber_delta=huber_delta,
            damping=damping,
            ego_irls_iters=ego_irls_iters,
            ego_motion_threshold=ego_motion_threshold,
            ego_motion_temperature=ego_motion_temperature,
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
