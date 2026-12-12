"""Loss composition and scheduling decoupled from PyTorch Lightning."""

from __future__ import annotations

from dataclasses import asdict

import torch
import torch.nn as nn
from torch import Tensor

from trajseg.core import LossConfig, LossOutput, PointBatch, SegPrediction
from trajseg.modeling.losses.flow_smooth import FlowSmoothLoss
from trajseg.modeling.losses.point_smooth import PointSmoothLoss
from trajseg.modeling.losses.trajectory import TrajectoryLoss3D


class LossComposer(nn.Module):
    """Combines rigid SE(3) flow, ramped spatial smoothness, and multi-step trajectory losses."""

    def __init__(self, cfg: LossConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.flow_smooth = FlowSmoothLoss(**asdict(cfg.flow_smooth))
        self.point_smooth = PointSmoothLoss(
            w_knn=cfg.point_smooth.w_knn,
            w_ball_q=cfg.point_smooth.w_ball_q,
            knn_backend=cfg.point_smooth.knn_backend,
            max_points=cfg.point_smooth.max_points,
            knn_loss_params=asdict(cfg.point_smooth.knn_loss_params),
            ball_q_loss_params=asdict(cfg.point_smooth.ball_q_loss_params),
        )
        self.trajectory: TrajectoryLoss3D | None = (
            TrajectoryLoss3D(**asdict(cfg.trajectory)) if cfg.trajectory_weight > 0.0 else None
        )

    def point_smooth_weight(self, step: int) -> float:
        base_weight = float(self.cfg.point_smooth_weight)
        if base_weight <= 0.0:
            return 0.0
        start = int(self.cfg.point_smooth.warmup_start_step)
        end = int(self.cfg.point_smooth.warmup_end_step)
        if step < start:
            return 0.0
        if end <= start or step >= end:
            return base_weight
        return base_weight * ((step - start) / float(end - start))

    def forward(
        self,
        pred: SegPrediction,
        batch: PointBatch,
        *,
        step: int,
        include_trajectory: bool = True,
    ) -> LossOutput:
        device = pred.pred_masks[0].device if pred.pred_masks else torch.device("cpu")
        total = torch.tensor(0.0, device=device)
        components: dict[str, Tensor] = {}
        scalars: dict[str, float] = {}

        if self.cfg.flow_smooth_weight > 0.0 and batch.flows is not None:
            raw_flow = self.flow_smooth(
                batch.points, pred.pred_masks, batch.flows, valid_masks=pred.valid_masks
            )
            weighted_flow = self.cfg.flow_smooth_weight * raw_flow
            total = total + weighted_flow
            components["flow_smooth"] = weighted_flow.detach()
            components["flow_smooth_raw"] = raw_flow.detach()

        ps_w = self.point_smooth_weight(step)
        scalars["point_smooth_weight"] = ps_w
        if ps_w > 0.0:
            raw_ps = self.point_smooth(batch.points, pred.pred_masks)
            weighted_ps = ps_w * raw_ps
            total = total + weighted_ps
            components["point_smooth"] = weighted_ps.detach()
            components["point_smooth_raw"] = raw_ps.detach()
        else:
            components["point_smooth_raw"] = torch.tensor(0.0, device=device)

        if (
            include_trajectory
            and self.trajectory is not None
            and self.cfg.trajectory_weight > 0.0
            and batch.multi_flows is not None
        ):
            raw_traj = self.trajectory(
                batch.points, pred.pred_masks, batch.multi_flows, valid_masks=pred.valid_masks
            )
            weighted_traj = self.cfg.trajectory_weight * raw_traj
            total = total + weighted_traj
            components["trajectory"] = weighted_traj.detach()

        return LossOutput(total=total, components=components, scalars=scalars)
