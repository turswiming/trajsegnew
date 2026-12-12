"""Pure-math robust SE(3) ego-motion estimation shared by losses and evaluation metrics."""

from __future__ import annotations

import torch
from torch import Tensor

from trajseg.math.se3 import apply_se3, optimize_se3_irls


@torch.no_grad()
def estimate_ego_motion_se3(
    pts: Tensor,
    target_pts: Tensor,
    *,
    num_iters: int = 4,
    huber_delta: float = 0.05,
    damping: float = 1e-3,
    downsample_ratio: int = 1,
    valid_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Estimate dominant scene ego-motion `(R_ego [3, 3], t_ego [3])` on SE(3) via Huber IRLS."""
    device = pts.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        pts32 = pts.float()
        tgt32 = target_pts.float()
        n_pts = pts32.shape[0]
        if n_pts < 4:
            return (
                torch.eye(3, dtype=torch.float32, device=device),
                torch.zeros(3, dtype=torch.float32, device=device),
            )
        finite = torch.isfinite(pts32).all(dim=-1) & torch.isfinite(tgt32).all(dim=-1)
        if valid_mask is not None:
            finite = finite & valid_mask.to(device).bool()
        if downsample_ratio > 1 and n_pts > downsample_ratio * 4:
            pts32 = pts32[::downsample_ratio]
            tgt32 = tgt32[::downsample_ratio]
            finite = finite[::downsample_ratio]
        safe_pts = torch.where(finite.unsqueeze(-1), pts32, torch.zeros_like(pts32))
        safe_tgt = torch.where(finite.unsqueeze(-1), tgt32, torch.zeros_like(tgt32))
        weights = finite.to(torch.float32).unsqueeze(0)
        r_ego, t_ego = optimize_se3_irls(
            p=safe_pts,
            q=safe_tgt,
            weights=weights,
            num_iters=num_iters,
            huber_delta=huber_delta,
            damping=damping,
            differentiable_last_step=False,
        )
        return r_ego[0], t_ego[0]


@torch.no_grad()
def compute_ego_residuals(
    pts: Tensor,
    flow: Tensor,
    *,
    num_iters: int = 4,
    huber_delta: float = 0.05,
    damping: float = 1e-3,
    downsample_ratio: int = 4,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Compute per-point ego-compensated motion residual norms `||R_ego p + t_ego - (p + f)||_2` (m)."""
    device = pts.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        pts32 = pts.float()
        flow32 = flow.float()
        finite = torch.isfinite(pts32).all(dim=-1) & torch.isfinite(flow32).all(dim=-1)
        if valid_mask is not None:
            finite = finite & valid_mask.to(device).bool()
        safe_pts = torch.where(finite.unsqueeze(-1), pts32, torch.zeros_like(pts32))
        safe_flow = torch.where(finite.unsqueeze(-1), flow32, torch.zeros_like(flow32))
        if pts32.shape[0] < 4:
            return torch.linalg.norm(safe_flow, dim=-1) * finite.to(torch.float32)
        tgt32 = safe_pts + safe_flow
        r_ego, t_ego = estimate_ego_motion_se3(
            safe_pts,
            tgt32,
            num_iters=num_iters,
            huber_delta=huber_delta,
            damping=damping,
            downsample_ratio=downsample_ratio,
            valid_mask=finite,
        )
        ego_pred = apply_se3(r_ego.unsqueeze(0), t_ego.unsqueeze(0), safe_pts)[0]
        return torch.linalg.norm(ego_pred - tgt32, dim=-1) * finite.to(torch.float32)
