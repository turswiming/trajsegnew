"""Pure-L2 batched SE(3) rigid-body manifold flow consistency loss (OGC-style Kabsch + GN)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from torch import Tensor

from trajseg.math import apply_se3, optimize_se3_l2_batched


class FlowSmoothLoss(nn.Module):
    """Pure-L2 SE(3) rigid-body flow consistency loss via batched Kabsch + differentiable GN.

    For each frame and each predicted soft mask slot `M_k`, computes the globally optimal rigid
    transform `(R_k, t_k) in SE(3)` via batched weighted Kabsch SVD plus one optional damped
    differentiable L2 Gauss-Newton step, then minimizes the squared rigid-motion residual:
      - `composite_residual=False`: `(1/N) sum_{k,i} M_{k,i} || R_k p_i + t_k - (p_i + f_i) ||_2^2`
      - `composite_residual=True`:  `(1/N) sum_i || sum_k M_{k,i}(R_k p_i + t_k) - (p_i + f_i) ||_2^2`
    """

    def __init__(
        self,
        max_flow_norm: float = 4.0,
        composite_residual: bool = False,
        downsample_ratio: int = 1,
        damping: float = 1e-3,
        differentiable_gn_step: bool = True,
    ) -> None:
        super().__init__()
        self.max_flow_norm = float(max_flow_norm)
        self.composite_residual = bool(composite_residual)
        self.downsample_ratio = max(1, int(downsample_ratio))
        self.damping = float(damping)
        self.differentiable_gn_step = bool(differentiable_gn_step)

    def _sanitize_sample(
        self,
        pts: Tensor,
        mask_probs: Tensor,
        flow: Tensor,
        valid_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Slice, cast to FP32, and return `(pts, target_pts, probs, valid_f)` with zero CPU-GPU sync."""
        device = mask_probs.device
        if valid_mask is not None:
            vm = valid_mask.to(device).bool()
            pts = pts[vm]
            mask_probs = mask_probs[:, vm]
            flow = flow[vm]

        pts32 = pts.float()
        probs32 = mask_probs.float().clamp(min=0.0, max=1.0)
        flow32 = flow.float()

        if self.downsample_ratio > 1 and pts32.shape[0] > self.downsample_ratio * 4:
            pts32 = pts32[:: self.downsample_ratio]
            probs32 = probs32[:, :: self.downsample_ratio]
            flow32 = flow32[:: self.downsample_ratio]

        finite = torch.isfinite(pts32).all(dim=-1) & torch.isfinite(flow32).all(dim=-1)
        safe_pts = torch.where(finite.unsqueeze(-1), pts32, torch.zeros_like(pts32))
        safe_flow = torch.where(finite.unsqueeze(-1), flow32, torch.zeros_like(flow32))
        if self.max_flow_norm > 0.0:
            flow_norm = torch.linalg.norm(safe_flow, dim=-1)
            finite = finite & (flow_norm <= self.max_flow_norm)
            safe_flow = torch.where(finite.unsqueeze(-1), safe_flow, torch.zeros_like(safe_flow))

        return safe_pts, safe_pts + safe_flow, probs32, finite.to(torch.float32)

    def forward(
        self,
        point_positions: Sequence[Tensor],
        masks: Sequence[Tensor],
        flows: Sequence[Tensor],
        valid_masks: Sequence[Tensor] | None = None,
    ) -> Tensor:
        if not point_positions:
            return torch.tensor(0.0)

        device = masks[0].device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            active_pts: list[Tensor] = []
            active_tgts: list[Tensor] = []
            active_probs: list[Tensor] = []
            active_valid_f: list[Tensor] = []
            active_weights: list[Tensor] = []
            sample_indices: list[int] = []
            losses: list[Tensor] = [
                masks[b].float().sum() * 0.0 for b in range(len(point_positions))
            ]

            for b in range(len(point_positions)):
                pts_b, tgt_b, probs_b, valid_f = self._sanitize_sample(
                    pts=point_positions[b].to(device),
                    mask_probs=masks[b].to(device),
                    flow=flows[b].to(device),
                    valid_mask=valid_masks[b] if valid_masks is not None else None,
                )
                if pts_b.shape[0] < 4:
                    continue
                active_pts.append(pts_b)
                active_tgts.append(tgt_b)
                active_probs.append(probs_b)
                active_valid_f.append(valid_f)
                active_weights.append(probs_b * valid_f.unsqueeze(0))
                sample_indices.append(b)

            if not active_pts:
                return torch.stack(losses).mean()

            rot_list, trans_list = optimize_se3_l2_batched(
                pts_list=active_pts,
                tgt_list=active_tgts,
                weights_list=active_weights,
                damping=self.damping,
                differentiable_gn_step=self.differentiable_gn_step,
            )

            for idx, b in enumerate(sample_indices):
                pts_b = active_pts[idx]
                tgt_b = active_tgts[idx]
                probs_b = active_probs[idx]
                valid_f = active_valid_f[idx]
                sw = active_weights[idx]

                pred_target_k = apply_se3(rot_list[idx], trans_list[idx], pts_b)  # [K, N, 3]
                valid_count = valid_f.sum().clamp_min(1.0)
                if self.composite_residual:
                    pred_target = (probs_b.unsqueeze(-1) * pred_target_k).sum(dim=0)  # [N, 3]
                    sq_err = (pred_target - tgt_b).pow(2).sum(dim=-1)  # [N]
                    losses[b] = (valid_f * sq_err).sum() / valid_count
                else:
                    sq_err_k = (pred_target_k - tgt_b.unsqueeze(0)).pow(2).sum(dim=-1)  # [K, N]
                    losses[b] = (sw * sq_err_k).sum() / valid_count

            return torch.stack(losses).mean()
