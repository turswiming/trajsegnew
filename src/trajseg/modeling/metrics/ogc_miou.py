"""Evaluation metrics for 3D scene flow and OGC-protocol instance segmentation.

Depends ONLY on `trajseg.math` and `trajseg.core` — completely decoupled from training losses.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from trajseg.core import PointBatch, SegPrediction
from trajseg.math import compute_ego_residuals


def compute_epe(pred_flow: Tensor, gt_flow: Tensor, mask: Tensor | None = None) -> float:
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
    return compute_acc_strict(pred_flow, gt_flow, mask=mask, threshold=threshold)


def _compute_best_instance_ious(
    pred_mask: Tensor,
    gt_mask: Tensor,
    min_points: int = 100,
) -> tuple[Tensor, Tensor] | None:
    if pred_mask.ndim != 2 or gt_mask.ndim != 2:
        raise ValueError(f"Expected 2D masks [K, N], got {pred_mask.shape} and {gt_mask.shape}")

    n_common = min(pred_mask.shape[1], gt_mask.shape[1])
    if n_common == 0:
        return None
    pred_mask = pred_mask[:, :n_common]
    gt_mask = gt_mask[:, :n_common]

    pred_argmax = torch.argmax(pred_mask, dim=0)
    pred_onehot = F.one_hot(pred_argmax, num_classes=pred_mask.shape[0]).permute(1, 0).float()
    gt_binary = (gt_mask > 0.5).float()

    gt_sizes = gt_binary.sum(dim=1)
    valid_gt = gt_sizes >= min_points
    if not torch.any(valid_gt):
        return None

    gt_binary = gt_binary[valid_gt]
    gt_sizes = gt_sizes[valid_gt]
    pred_sizes = pred_onehot.sum(dim=1)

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
    """Compute overall, moving-instance, and static-instance mIoU under the OGC protocol."""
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


def _to_gt_onehot(instance_label: Tensor) -> Tensor | None:
    if instance_label.ndim != 1:
        return instance_label.float()
    valid_mask = instance_label >= 0
    if not valid_mask.any():
        return None
    unique_labels, remapped = torch.unique(instance_label[valid_mask], return_inverse=True)
    num_instances = int(unique_labels.shape[0])
    if num_instances == 0:
        return None
    full_remapped = torch.zeros_like(instance_label, dtype=torch.long)
    full_remapped[valid_mask] = remapped.long()
    gt_onehot = F.one_hot(full_remapped, num_classes=num_instances).permute(1, 0).float()
    gt_onehot[:, ~valid_mask] = 0.0
    return gt_onehot


@torch.no_grad()
def evaluate_batch_miou(
    pred: SegPrediction,
    batch: PointBatch,
    *,
    motion_threshold: float = 0.05,
    ego_irls_iters: int = 4,
    ego_damping: float = 1e-3,
    ego_downsample: int = 4,
    min_points: int = 100,
) -> dict[str, list[float]]:
    """Evaluate per-sample all / moving / static mIoU across a `PointBatch`."""
    results: dict[str, list[float]] = {"all": [], "moving": [], "static": []}
    if batch.instance_labels is None or batch.flows is None:
        return results

    for i in range(batch.batch_size):
        pred_mask_i = pred.pred_masks[i]
        inst_label = batch.instance_labels[i]
        ego_res = compute_ego_residuals(
            batch.points[i],
            batch.flows[i],
            num_iters=ego_irls_iters,
            huber_delta=motion_threshold,
            damping=ego_damping,
            downsample_ratio=ego_downsample,
        )
        if batch.eval_masks is not None:
            ev = batch.eval_masks[i].bool().view(-1)
            if ev.shape[0] == pred_mask_i.shape[1] and ev.any():
                pred_mask_i = pred_mask_i[:, ev]
                inst_label = inst_label[ev] if inst_label.ndim == 1 else inst_label[:, ev]
                ego_res = ego_res[ev]

        gt_onehot = _to_gt_onehot(inst_label)
        if gt_onehot is None:
            continue

        breakdown = calculate_miou_breakdown(
            pred_mask_i,
            gt_onehot,
            point_motion_mag=ego_res,
            motion_threshold=motion_threshold,
            min_points=min_points,
        )
        for key in ("all", "moving", "static"):
            val = breakdown[key]
            if val is not None:
                results[key].append(val)

    return results
