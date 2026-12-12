"""Evaluation metrics for 3D scene flow and official OGC-protocol instance segmentation.

Aligned with `vLAR-group/OGC/metrics/seg_metric.py`:
- Clustering metrics (`mIoU`, `mIoU_moving`, `mIoU_static`, `RI`):
  * Ignores GT instances with `< min_points` (and unlabeled points) on BOTH GT and prediction masks.
  * Computes exact intersection/union counts with autocast disabled (BF16-safe).
  * Uses strict 1-to-1 Hungarian matching (`scipy.optimize.linear_sum_assignment`).
  * Computes exact OGC Rand Index in O(G * K) memory via the contingency matrix.
- Detection / Panoptic metrics (`AP`, `PQ`, `F1`, `Precision`, `Recall`):
  * Matches predictions at IoU >= 0.5, excludes predictions with >50% overlap on ignored GT,
    subtracts ignored GT overlap from predicted areas, and computes 101-point COCO AP.

Depends ONLY on `trajseg.math` and `trajseg.core` — completely decoupled from training losses.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import Tensor

from trajseg.core import PointBatch, SegPrediction
from trajseg.math import compute_ego_residuals


def compute_epe(pred_flow: Tensor, gt_flow: Tensor, mask: Tensor | None = None) -> float:
    epe = torch.linalg.norm(pred_flow.float() - gt_flow.float(), dim=1)
    if mask is not None:
        epe = epe[mask]
    return float(epe.mean().item()) if epe.numel() > 0 else 0.0


def compute_acc_strict(
    pred_flow: Tensor,
    gt_flow: Tensor,
    mask: Tensor | None = None,
    threshold: float = 0.05,
) -> float:
    epe = torch.linalg.norm(pred_flow.float() - gt_flow.float(), dim=1)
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


def _compute_ogc_clustering_metrics(
    pred_mask: Tensor,
    gt_mask: Tensor,
    min_points: int = 100,
) -> tuple[Tensor, Tensor, float] | None:
    """Compute exact 1-to-1 Hungarian matched IoUs and OGC Rand Index (BF16-safe).

    Returns:
        `(matched_ious [G_valid], valid_gt_binary [G_valid, N], rand_index)` or `None`.
    """
    if pred_mask.ndim != 2 or gt_mask.ndim != 2:
        raise ValueError(f"Expected 2D masks [K, N], got {pred_mask.shape} and {gt_mask.shape}")

    n_common = min(pred_mask.shape[1], gt_mask.shape[1])
    if n_common == 0:
        return None

    device = pred_mask.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        pred_sub = pred_mask[:, :n_common].float()
        gt_binary_all = (gt_mask[:, :n_common] > 0.5).to(torch.float64)

        gt_sizes_all = gt_binary_all.sum(dim=1)
        valid_gt_mask = gt_sizes_all >= float(min_points)
        if not torch.any(valid_gt_mask):
            return None

        gt_binary = gt_binary_all[valid_gt_mask]  # [G_valid, N]
        # OGC ClusteringMetrics protocol: mask out ignored points on BOTH GT and prediction.
        valid_points = gt_binary.sum(dim=0) > 0.5  # [N]
        n_valid = int(valid_points.sum().item())
        if n_valid == 0:
            return None

        gt_valid = gt_binary[:, valid_points]  # [G_valid, N_valid]
        pred_argmax = torch.argmax(pred_sub[:, valid_points], dim=0)  # [N_valid]
        k_pred = int(pred_sub.shape[0])
        pred_onehot = (
            F.one_hot(pred_argmax, num_classes=k_pred).permute(1, 0).to(torch.float64)
        )  # [K, N_valid]

        # Exact float64 counts (exact integers up to 2^53) — immune to BF16/FP16 rounding.
        intersections = gt_valid @ pred_onehot.t()  # [G_valid, K]
        gt_sizes = gt_valid.sum(dim=1)  # [G_valid]
        pred_sizes = pred_onehot.sum(dim=1)  # [K]
        unions = gt_sizes.unsqueeze(1) + pred_sizes.unsqueeze(0) - intersections
        ious = torch.where(unions > 0.0, intersections / unions.clamp_min(1.0), torch.zeros_like(unions))

        ious_np = ious.detach().cpu().numpy()
        g_valid = ious_np.shape[0]
        row_ind, col_ind = linear_sum_assignment(ious_np, maximize=True)
        matched_np = np.zeros((g_valid,), dtype=np.float64)
        matched_np[row_ind] = ious_np[row_ind, col_ind]
        matched_ious = torch.from_numpy(matched_np).to(device=device, dtype=torch.float32)

        # Exact OGC Rand Index in O(G * K) memory via contingency matrix identity:
        # RI = (N^2 - sum(a_i^2) - sum(b_j^2) + 2 * sum(c_ij^2)) / N^2
        inter_np = intersections.detach().cpu().numpy()
        a_sq = float(np.sum(gt_sizes.detach().cpu().numpy() ** 2))
        b_sq = float(np.sum(pred_sizes.detach().cpu().numpy() ** 2))
        c_sq = float(np.sum(inter_np**2))
        n_sq = float(n_valid) * float(n_valid)
        rand_index = float(np.clip((n_sq - a_sq - b_sq + 2.0 * c_sq) / max(n_sq, 1.0), 0.0, 1.0))

        return matched_ious, gt_binary.to(torch.float32), rand_index


def eval_ogc_panoptic_frame(
    pred_probs: Tensor,
    gt_mask: Tensor,
    min_points: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Single-frame OGC `eval_segm` returning `(pred_iou, pred_matched, confidence, n_gt_inst)`."""
    n_common = min(pred_probs.shape[1], gt_mask.shape[1])
    if n_common == 0:
        return (
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            0,
        )

    device = pred_probs.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        probs = pred_probs[:, :n_common].float()
        gt_all = (gt_mask[:, :n_common] > 0.5).to(torch.float64)  # [G_all, N]
        gt_sizes_all = gt_all.sum(dim=1)  # [G_all]

        pred_argmax = torch.argmax(probs, dim=0)  # [N]
        active_pred_ids, pred_inv, pred_counts = torch.unique(
            pred_argmax, return_inverse=True, return_counts=True
        )
        n_pred_raw = int(active_pred_ids.shape[0])
        if n_pred_raw == 0:
            n_gt_valid = int((gt_sizes_all >= float(min_points)).sum().item())
            return (
                np.zeros((0,), dtype=np.float64),
                np.zeros((0,), dtype=np.float64),
                np.zeros((0,), dtype=np.float64),
                n_gt_valid,
            )

        pred_onehot = F.one_hot(pred_inv, num_classes=n_pred_raw).permute(1, 0).to(torch.float64)
        inter_all = (gt_all @ pred_onehot.t()).detach().cpu().numpy()  # [G_all, K_active]
        gt_sizes_np = gt_sizes_all.detach().cpu().numpy()
        pred_sizes_total = pred_counts.to(torch.float64).detach().cpu().numpy()

        ignore_gt = gt_sizes_np < float(min_points)
        valid_gt = ~ignore_gt
        n_gt_inst = int(np.sum(valid_gt))

        # Ignored area includes both too-small GT objects and unlabeled points (if any).
        unlabeled_pred = np.maximum(pred_sizes_total - np.sum(inter_all, axis=0), 0.0)
        ignored_area = (
            np.sum(inter_all[ignore_gt], axis=0) if np.any(ignore_gt) else np.zeros_like(pred_sizes_total)
        ) + unlabeled_pred

        pred_ignore_ratio = ignored_area / np.maximum(pred_sizes_total, 1.0)
        invalid_pred = pred_ignore_ratio > 0.5
        pred_sizes_clean = pred_sizes_total - ignored_area
        valid_pred = (pred_sizes_clean > 0.0) & (~invalid_pred)

        if not np.any(valid_pred):
            return (
                np.zeros((0,), dtype=np.float64),
                np.zeros((0,), dtype=np.float64),
                np.zeros((0,), dtype=np.float64),
                n_gt_inst,
            )

        valid_pred_indices = np.where(valid_pred)[0]
        # Per-predicted-mask mean confidence (OGC `eval_segm` L80-L83)
        probs_active = probs[active_pred_ids]  # [K_active, N]
        confidences = np.zeros((len(valid_pred_indices),), dtype=np.float64)
        for out_j, raw_j in enumerate(valid_pred_indices):
            member_mask = pred_inv == int(raw_j)
            confidences[out_j] = float(probs_active[int(raw_j), member_mask].mean().item())

        if n_gt_inst == 0:
            zeros = np.zeros((len(valid_pred_indices),), dtype=np.float64)
            return zeros, zeros.copy(), confidences, 0

        inter_v = inter_all[valid_gt][:, valid_pred]  # [G_valid, K_valid]
        gt_s = gt_sizes_np[valid_gt]
        pred_s = pred_sizes_clean[valid_pred]
        union_v = gt_s[:, None] + pred_s[None, :] - inter_v
        iou_v = np.where(union_v > 0.0, inter_v / np.maximum(union_v, 1.0), 0.0)

        # For IoU >= 0.5 over disjoint partitions, greedy max is provably 1-to-1.
        pred_iou = iou_v.max(axis=0)
        pred_matched = (pred_iou >= 0.5).astype(np.float64)
        return pred_iou, pred_matched, confidences, n_gt_inst


def calculate_ogc_ap(
    pred_matched: np.ndarray,
    confidence: np.ndarray,
    n_gt_inst: int,
    eps: float = 1e-10,
) -> float | None:
    """101-point MS-COCO AP exactly matching OGC `calculate_AP`."""
    if n_gt_inst <= 0:
        return None
    if pred_matched.size == 0:
        return 0.0

    order = np.argsort(-confidence, kind="mergesort")
    matched_sorted = pred_matched[order]
    tp = np.cumsum(matched_sorted)
    fp = np.cumsum(1.0 - matched_sorted)
    precisions = (tp / np.maximum(tp + fp, eps)).tolist()
    recalls = (tp / float(n_gt_inst)).tolist()

    for i in range(len(precisions) - 1, 0, -1):
        precisions[i - 1] = max(precisions[i - 1], precisions[i])

    recall_thresholds = np.linspace(0.0, 1.0, 101, endpoint=True)
    inds = np.searchsorted(recalls, recall_thresholds, side="left").tolist()
    queried = np.zeros(len(recall_thresholds), dtype=np.float64)
    for rid, pid in enumerate(inds):
        if pid < len(precisions):
            queried[rid] = precisions[pid]
    return float(np.mean(queried))


def calculate_ogc_pq_f1(
    pred_iou: np.ndarray,
    pred_matched: np.ndarray,
    n_gt_inst: int,
    eps: float = 1e-10,
) -> dict[str, float] | None:
    """Panoptic Quality, F1, Precision, and Recall exactly matching OGC `calculate_PQ_F1`."""
    if n_gt_inst <= 0 and pred_matched.size == 0:
        return None
    tp = float(pred_matched.sum())
    tp_iou = float(pred_iou[pred_matched > 0.0].sum()) if pred_matched.size > 0 else 0.0
    fp = float(pred_matched.size) - tp
    fn = float(n_gt_inst) - tp

    pq = tp_iou / max(tp + 0.5 * fp + 0.5 * fn, eps)
    pre = tp / max(tp + fp, eps)
    rec = tp / max(tp + fn, eps)
    f1 = (2.0 * pre * rec) / max(pre + rec, eps)
    return {"pq": pq, "f1": f1, "precision": pre, "recall": rec}


def calculate_miou(
    pred_mask: Tensor,
    gt_mask: Tensor,
    min_points: int = 100,
) -> Tensor | None:
    """Compute instance-level 1-to-1 Hungarian matched mIoU (official OGC protocol)."""
    res = _compute_ogc_clustering_metrics(pred_mask, gt_mask, min_points=min_points)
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
    background_gt_mask: Tensor | None = None,
) -> dict[str, float | None]:
    """Compute overall, moving-instance, static-instance mIoU and Rand Index (OGC protocol).

    When `background_gt_mask` (`[G]` bool) is provided, background rows participate in overall
    OGC `all` mIoU and `ri` (matching official OGC Waymo/KITTI protocol), while `moving` and
    `static` report foreground-instance breakdown (so `static` reflects parked objects, not road).
    """
    res = _compute_ogc_clustering_metrics(pred_mask, gt_mask, min_points=min_points)
    if res is None:
        return {"all": None, "moving": None, "static": None, "ri": None}

    matched_ious, gt_binary, rand_index = res
    n_common = gt_binary.shape[1]
    motion = point_motion_mag[:n_common].float()

    gt_sizes_all = (gt_mask[:, :n_common] > 0.5).sum(dim=1)
    valid_gt_mask = gt_sizes_all >= float(min_points)
    if background_gt_mask is not None:
        is_bg = background_gt_mask.to(device=gt_binary.device, dtype=torch.bool)[valid_gt_mask]
    else:
        is_bg = torch.zeros(gt_binary.shape[0], dtype=torch.bool, device=gt_binary.device)
    is_fg = ~is_bg

    is_moving = torch.zeros(gt_binary.shape[0], dtype=torch.bool, device=gt_binary.device)
    for g in range(gt_binary.shape[0]):
        if is_bg[g]:
            continue
        pts_motion = motion[gt_binary[g] > 0.5]
        if pts_motion.numel() > 0:
            is_moving[g] = torch.median(pts_motion) >= motion_threshold

    def _safe_mean(vals: Tensor) -> float | None:
        if vals.numel() == 0:
            return None
        m = vals.mean()
        return None if torch.isnan(m) else float(m.item())

    return {
        "all": _safe_mean(matched_ious),
        "moving": _safe_mean(matched_ious[is_fg & is_moving]),
        "static": _safe_mean(matched_ious[is_fg & (~is_moving)]),
        "ri": rand_index,
    }


def _to_gt_onehot(instance_label: Tensor) -> tuple[Tensor, Tensor] | None:
    """Convert 1D instance IDs into `(gt_onehot [G, N], is_background [G])`.

    Follows OGC Waymo/KITTI protocol: `-1` (road/buildings background in AV2) is kept as a valid
    background segment (never ignored), while `>= 0` are foreground instance segments.
    """
    if instance_label.ndim != 1:
        g_cnt = int(instance_label.shape[0])
        return instance_label.float(), torch.zeros(g_cnt, dtype=torch.bool, device=instance_label.device)
    if instance_label.numel() == 0:
        return None

    unique_labels, remapped = torch.unique(instance_label, sorted=True, return_inverse=True)
    num_segments = int(unique_labels.shape[0])
    if num_segments == 0:
        return None
    gt_onehot = F.one_hot(remapped.long(), num_classes=num_segments).permute(1, 0).float()
    is_background = unique_labels < 0
    return gt_onehot, is_background


@dataclass
class OGCEvalAccumulator:
    """Dataset-level accumulator for all official OGC metrics across validation batches."""

    miou_all: list[float] = field(default_factory=list)
    miou_moving: list[float] = field(default_factory=list)
    miou_static: list[float] = field(default_factory=list)
    rand_indices: list[float] = field(default_factory=list)
    pred_ious: list[np.ndarray] = field(default_factory=list)
    pred_matched: list[np.ndarray] = field(default_factory=list)
    confidences: list[np.ndarray] = field(default_factory=list)
    total_gt_inst: int = 0

    def reset(self) -> None:
        self.miou_all.clear()
        self.miou_moving.clear()
        self.miou_static.clear()
        self.rand_indices.clear()
        self.pred_ious.clear()
        self.pred_matched.clear()
        self.confidences.clear()
        self.total_gt_inst = 0

    @torch.no_grad()
    def update(
        self,
        pred: SegPrediction,
        batch: PointBatch,
        *,
        motion_threshold: float = 0.05,
        ego_irls_iters: int = 4,
        ego_damping: float = 1e-3,
        ego_downsample: int = 4,
        min_points: int = 100,
    ) -> dict[str, list[float]]:
        batch_summary: dict[str, list[float]] = {
            "all": [],
            "moving": [],
            "static": [],
            "ri": [],
        }
        if batch.instance_labels is None or batch.flows is None:
            return batch_summary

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
                if ev.shape[0] == pred_mask_i.shape[1]:
                    if not ev.any():
                        # Skip frames with zero evaluable points (never fall back to full frame).
                        continue
                    pred_mask_i = pred_mask_i[:, ev]
                    inst_label = inst_label[ev] if inst_label.ndim == 1 else inst_label[:, ev]
                    ego_res = ego_res[ev]

            gt_converted = _to_gt_onehot(inst_label)
            if gt_converted is None:
                continue
            gt_onehot, is_bg_gt = gt_converted

            breakdown = calculate_miou_breakdown(
                pred_mask_i,
                gt_onehot,
                point_motion_mag=ego_res,
                motion_threshold=motion_threshold,
                min_points=min_points,
                background_gt_mask=is_bg_gt,
            )
            if breakdown["all"] is not None:
                self.miou_all.append(breakdown["all"])
                batch_summary["all"].append(breakdown["all"])
            if breakdown["moving"] is not None:
                self.miou_moving.append(breakdown["moving"])
                batch_summary["moving"].append(breakdown["moving"])
            if breakdown["static"] is not None:
                self.miou_static.append(breakdown["static"])
                batch_summary["static"].append(breakdown["static"])
            if breakdown["ri"] is not None:
                self.rand_indices.append(breakdown["ri"])
                batch_summary["ri"].append(breakdown["ri"])

            p_iou, p_match, p_conf, n_gt = eval_ogc_panoptic_frame(
                pred_mask_i, gt_onehot, min_points=min_points
            )
            self.pred_ious.append(p_iou)
            self.pred_matched.append(p_match)
            self.confidences.append(p_conf)
            self.total_gt_inst += n_gt

        return batch_summary

    def compute(self) -> dict[str, float]:
        metrics: dict[str, float] = {}
        if self.miou_all:
            metrics["miou"] = float(np.mean(self.miou_all))
        if self.miou_moving:
            metrics["miou_moving"] = float(np.mean(self.miou_moving))
        if self.miou_static:
            metrics["miou_static"] = float(np.mean(self.miou_static))
        if self.rand_indices:
            metrics["ri"] = float(np.mean(self.rand_indices))

        if self.pred_matched:
            all_iou = np.concatenate(self.pred_ious)
            all_matched = np.concatenate(self.pred_matched)
            all_conf = np.concatenate(self.confidences)
            pq_f1 = calculate_ogc_pq_f1(all_iou, all_matched, self.total_gt_inst)
            if pq_f1 is not None:
                metrics.update(pq_f1)
            ap = calculate_ogc_ap(all_matched, all_conf, self.total_gt_inst)
            if ap is not None:
                metrics["ap"] = ap
        return metrics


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
    """Evaluate per-sample all / moving / static mIoU & RI across a single `PointBatch`."""
    acc = OGCEvalAccumulator()
    return acc.update(
        pred,
        batch,
        motion_threshold=motion_threshold,
        ego_irls_iters=ego_irls_iters,
        ego_damping=ego_damping,
        ego_downsample=ego_downsample,
        min_points=min_points,
    )
