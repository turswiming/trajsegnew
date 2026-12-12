"""Evaluation metrics for 3D scene flow and instance segmentation (Single Source of Truth)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def compute_epe(pred_flow: Tensor, gt_flow: Tensor, mask: Tensor | None = None) -> float:
    """Compute mean End-Point Error (EPE) in meters."""
    epe = torch.linalg.norm(pred_flow - gt_flow, dim=1)
    if mask is not None:
        epe = epe[mask]
    return float(epe.mean().item()) if epe.numel() > 0 else 0.0


def compute_acc_strict(
    pred_flow: Tensor,
    gt_flow: Tensor,
    mask: Tensor | None = None,
    threshold: float = 0.05,
) -> float:
    """Compute percentage of points with EPE < threshold."""
    epe = torch.linalg.norm(pred_flow - gt_flow, dim=1)
    if mask is not None:
        epe = epe[mask]
    return float((epe < threshold).float().mean().item() * 100.0) if epe.numel() > 0 else 0.0


def compute_acc_relax(
    pred_flow: Tensor,
    gt_flow: Tensor,
    mask: Tensor | None = None,
    threshold: float = 0.10,
) -> float:
    """Compute relaxed scene flow accuracy (default threshold = 0.10 m)."""
    return compute_acc_strict(pred_flow, gt_flow, mask=mask, threshold=threshold)


def _compute_best_instance_ious(
    pred_mask: Tensor,
    gt_mask: Tensor,
    min_points: int = 100,
) -> tuple[Tensor, Tensor] | None:
    """Return `(best_ious [K_valid], gt_binary_valid [K_valid, N])` under the OGC protocol."""
    if pred_mask.ndim != 2 or gt_mask.ndim != 2:
        raise ValueError(f"Expected 2D masks [K, N], got {pred_mask.shape} and {gt_mask.shape}")

    n_common = min(pred_mask.shape[1], gt_mask.shape[1])
    if n_common == 0:
        return None
    pred_mask = pred_mask[:, :n_common]
    gt_mask = gt_mask[:, :n_common]

    # Argmax is invariant to softmax, so this handles both raw logits and probabilities cleanly.
    pred_argmax = torch.argmax(pred_mask, dim=0)
    pred_onehot = F.one_hot(pred_argmax, num_classes=pred_mask.shape[0]).permute(1, 0).float()
    gt_binary = (gt_mask > 0.5).float()

    gt_sizes = gt_binary.sum(dim=1)  # [K_gt]
    valid_gt = gt_sizes >= min_points
    if not torch.any(valid_gt):
        return None

    gt_binary = gt_binary[valid_gt]
    gt_sizes = gt_sizes[valid_gt]
    pred_sizes = pred_onehot.sum(dim=1)  # [K_pred]

    # Vectorized IoU matrix: [K_gt_valid, K_pred]
    intersections = gt_binary @ pred_onehot.t()
    unions = gt_sizes.unsqueeze(1) + pred_sizes.unsqueeze(0) - intersections
    ious = torch.where(unions > 0, intersections / unions.clamp_min(1e-8), torch.zeros_like(unions))
    return ious.max(dim=1).values, gt_binary


def calculate_miou(
    pred_mask: Tensor,
    gt_mask: Tensor,
    min_points: int = 100,
) -> Tensor | None:
    """Compute instance-level mean best-matching IoU (OGC protocol)."""
    res = _compute_best_instance_ious(pred_mask, gt_mask, min_points=min_points)
    if res is None:
        return None
    mean_iou = res[0].mean()
    return None if torch.isnan(mean_iou) else mean_iou


def calculate_miou_breakdown(
    pred_mask: Tensor,
    gt_mask: Tensor,
    point_motion_mag: Tensor,
    motion_threshold: float = 0.05,
    min_points: int = 100,
) -> dict[str, float | None]:
    """Compute overall, moving-instance, and static-instance mIoU under the OGC protocol.

    Each valid GT instance is classified as moving if the median ego-compensated motion
    magnitude of its points is at least `motion_threshold` (meters/frame).
    """
    res = _compute_best_instance_ious(pred_mask, gt_mask, min_points=min_points)
    if res is None:
        return {"all": None, "moving": None, "static": None}

    best_ious, gt_binary = res
    n_common = gt_binary.shape[1]
    motion = point_motion_mag[:n_common].float()

    is_moving = torch.zeros(gt_binary.shape[0], dtype=torch.bool, device=gt_binary.device)
    for g in range(gt_binary.shape[0]):
        pts_motion = motion[gt_binary[g] > 0.5]
        if pts_motion.numel() > 0:
            is_moving[g] = torch.median(pts_motion) >= motion_threshold

    def _safe_mean(vals: Tensor) -> float | None:
        if vals.numel() == 0:
            return None
        m = vals.mean()
        return None if torch.isnan(m) else float(m.item())

    return {
        "all": _safe_mean(best_ious),
        "moving": _safe_mean(best_ious[is_moving]),
        "static": _safe_mean(best_ious[~is_moving]),
    }
