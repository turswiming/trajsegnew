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


def calculate_miou(
    pred_mask: Tensor,
    gt_mask: Tensor,
    min_points: int = 100,
) -> Tensor | None:
    """Compute instance-level mean best-matching IoU (OGC protocol).

    Args:
        pred_mask: `[K_pred, N]` predicted probabilities or logits (only argmax along dim=0 is used).
        gt_mask: `[K_gt, N]` binary/one-hot ground-truth instance masks.
        min_points: Minimum ground-truth instance size to include in evaluation.

    Returns:
        Scalar mean IoU tensor, or `None` if no GT instance has at least `min_points` points.
    """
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

    best_ious = ious.max(dim=1).values
    mean_iou = best_ious.mean()
    return None if torch.isnan(mean_iou) else mean_iou
