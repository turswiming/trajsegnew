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
        multi_flow_valid: Sequence[Tensor] | None = None,
    ) -> Tensor:
        if not point_positions or not masks or not multi_flows:
            return torch.tensor(0.0)

        num_horizons = max((int(mf.shape[0]) for mf in multi_flows if mf.ndim == 3), default=0)
        if num_horizons <= 0:
            return masks[0].sum() * 0.0

        total_loss = masks[0].sum() * 0.0
        weight_sum = 0.0
        for h_idx in range(num_horizons):
            sub_pts: list[Tensor] = []
            sub_masks: list[Tensor] = []
            sub_flows: list[Tensor] = []
            sub_valid: list[Tensor] | None = [] if valid_masks is not None else None

            for b, mf in enumerate(multi_flows):
                if mf.ndim != 3 or h_idx >= int(mf.shape[0]):
                    continue
                if multi_flow_valid is not None and not bool(multi_flow_valid[b][h_idx].item()):
                    continue
                sub_pts.append(point_positions[b])
                sub_masks.append(masks[b])
                sub_flows.append(mf[h_idx])
                if sub_valid is not None and valid_masks is not None:
                    sub_valid.append(valid_masks[b])

            if not sub_pts:
                continue

            w = self.step_decay**h_idx
            horizon_loss = self.se3_loss(
                point_positions=sub_pts,
                masks=sub_masks,
                flows=sub_flows,
                valid_masks=sub_valid,
            )
            total_loss = total_loss + w * horizon_loss
            weight_sum += w

        if weight_sum <= 0.0:
            return masks[0].sum() * 0.0
        return total_loss / weight_sum
