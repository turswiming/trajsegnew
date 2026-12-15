"""Loss composition and scheduling decoupled from PyTorch Lightning (supports voxel & point levels)."""

from __future__ import annotations

from dataclasses import asdict

import torch
import torch.nn as nn
from torch import Tensor

from trajseg.core import LossConfig, LossOutput, PointBatch, SegPrediction
from trajseg.modeling.losses.flow_smooth import FlowSmoothLoss
from trajseg.modeling.losses.point_smooth import PointSmoothLoss
from trajseg.modeling.losses.supervised import SupervisedHungarianLoss
from trajseg.modeling.losses.trajectory import TrajectoryLoss3D


def _scatter_mean_per_voxel(values: Tensor, index: Tensor, num_voxels: int) -> Tensor:
    """Aggregate `[M, ...]` per-point tensor into `[V, ...]` finite voxel means.

    Non-finite rows are excluded before averaging; voxels with zero finite rows become NaN
    so downstream losses filter them cleanly rather than poisoning neighboring valid voxels.
    """
    if num_voxels == 0:
        return values.new_empty((0, *values.shape[1:]))
    flat = values.reshape(values.shape[0], -1)
    finite = torch.isfinite(flat).all(dim=1)
    safe_flat = torch.where(finite.unsqueeze(1), flat, torch.zeros_like(flat))
    out = flat.new_zeros((num_voxels, flat.shape[1]))
    out.index_add_(0, index, safe_flat)
    counts = torch.zeros((num_voxels,), dtype=flat.dtype, device=flat.device)
    counts.index_add_(0, index, finite.to(flat.dtype))
    mean = out / counts.clamp_min(1.0).unsqueeze(1)
    mean = torch.where(counts.unsqueeze(1) > 0, mean, torch.full_like(mean, float("nan")))
    return mean.reshape((num_voxels, *values.shape[1:]))


class LossComposer(nn.Module):
    """Combines rigid SE(3) flow, ramped spatial smoothness, and multi-step trajectory losses."""

    def __init__(self, cfg: LossConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.flow_smooth = FlowSmoothLoss(**asdict(cfg.flow_smooth))
        self.point_smooth: PointSmoothLoss | None = (
            PointSmoothLoss(
                w_knn=cfg.point_smooth.w_knn,
                w_ball_q=cfg.point_smooth.w_ball_q,
                knn_backend=cfg.point_smooth.knn_backend,
                max_points=cfg.point_smooth.max_points,
                knn_loss_params=asdict(cfg.point_smooth.knn_loss_params),
                ball_q_loss_params=asdict(cfg.point_smooth.ball_q_loss_params),
                surface_aware=cfg.point_smooth.surface_aware,
                surface_normal_cos=cfg.point_smooth.surface_normal_cos,
                surface_planarity_thresh=cfg.point_smooth.surface_planarity_thresh,
                surface_sparse_radius=cfg.point_smooth.surface_sparse_radius,
                surface_concavity_thresh=cfg.point_smooth.surface_concavity_thresh,
                surface_repulsion_weight=cfg.point_smooth.surface_repulsion_weight,
            )
            if cfg.point_smooth_weight > 0.0
            else None
        )
        self.trajectory: TrajectoryLoss3D | None = (
            TrajectoryLoss3D(**asdict(cfg.trajectory)) if cfg.trajectory_weight > 0.0 else None
        )
        self.supervised: SupervisedHungarianLoss | None = (
            SupervisedHungarianLoss(**asdict(cfg.supervised))
            if cfg.supervised_weight > 0.0
            else None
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

    def _prepare_loss_targets(
        self,
        pred: SegPrediction,
        batch: PointBatch,
    ) -> tuple[list[Tensor], list[Tensor], list[Tensor] | None, list[Tensor] | None, list[Tensor] | None]:
        """Select either spatially uniform voxel-level or full point-level tensors for losses."""
        if self.cfg.loss_level == "point":
            return (
                batch.points,
                pred.pred_masks,
                batch.flows,
                batch.multi_flows,
                pred.valid_masks,
            )

        # Voxel-level mode: aggregate flows onto occupied 0.2m voxels (all voxels are valid!)
        voxel_flows: list[Tensor] | None = None
        if batch.flows is not None:
            voxel_flows = []
            for b, fl in enumerate(batch.flows):
                valid_idx = pred.valid_point_idxes[b]
                p2v = pred.point_to_voxel[b]
                num_v = pred.voxel_points[b].shape[0]
                voxel_flows.append(_scatter_mean_per_voxel(fl[valid_idx], p2v, num_v))

        voxel_multi_flows: list[Tensor] | None = None
        if batch.multi_flows is not None:
            voxel_multi_flows = []
            for b, mf in enumerate(batch.multi_flows):
                valid_idx = pred.valid_point_idxes[b]
                p2v = pred.point_to_voxel[b]
                num_v = pred.voxel_points[b].shape[0]
                # mf is [S, N, 3] -> transpose to [N, S, 3], scatter-mean -> [V, S, 3] -> [S, V, 3]
                mf_v = _scatter_mean_per_voxel(
                    mf[:, valid_idx].transpose(0, 1), p2v, num_v
                ).transpose(0, 1)
                voxel_multi_flows.append(mf_v)

        return (
            pred.voxel_points,
            pred.voxel_pred_masks,
            voxel_flows,
            voxel_multi_flows,
            None,
        )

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

        pts_in, masks_in, flows_in, multi_flows_in, valid_in = self._prepare_loss_targets(
            pred, batch
        )

        if self.cfg.flow_smooth_weight > 0.0 and flows_in is not None:
            raw_flow = self.flow_smooth(pts_in, masks_in, flows_in, valid_masks=valid_in)
            weighted_flow = self.cfg.flow_smooth_weight * raw_flow
            total = total + weighted_flow
            components["flow_smooth"] = weighted_flow.detach()
            components["flow_smooth_raw"] = raw_flow.detach()

        ps_w = self.point_smooth_weight(step)
        scalars["point_smooth_weight"] = ps_w
        if ps_w > 0.0 and self.point_smooth is not None:
            raw_ps = self.point_smooth(pts_in, masks_in)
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
            and multi_flows_in is not None
        ):
            raw_traj = self.trajectory(
                pts_in,
                masks_in,
                multi_flows_in,
                valid_masks=valid_in,
                multi_flow_valid=batch.multi_flow_valid,
            )
            weighted_traj = self.cfg.trajectory_weight * raw_traj
            total = total + weighted_traj
            components["trajectory"] = weighted_traj.detach()

        if self.cfg.supervised_weight > 0.0 and self.supervised is not None and batch.instance_labels is not None:
            raw_sup, mean_g = self.supervised(
                pred, batch, step=step, include_aux=include_trajectory
            )
            weighted_sup = self.cfg.supervised_weight * raw_sup
            total = total + weighted_sup
            components["supervised"] = weighted_sup.detach()
            components["supervised_raw"] = raw_sup.detach()
            scalars["matched_gt_count"] = mean_g
            if "flow_smooth_raw" not in components:
                components["flow_smooth_raw"] = raw_sup.detach()

        return LossOutput(total=total, components=components, scalars=scalars)
