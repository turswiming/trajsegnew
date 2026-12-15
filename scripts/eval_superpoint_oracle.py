"""Evaluate Oracle Under-Segmentation Upper Bound of Outdoor LiDAR Geometric Superpoints on AV2 seg_val.

Assigns each geometric superpoint its majority ground-truth instance label and computes:
  - Official `OGCEvalAccumulator` metrics (`mIoU`, `mov`, `sta`, `Rec50`, `Prec50`, `PQ50`, `F1@50`, `RI`)
  - Static Foreground Purity (`sta_purity`): fraction of static foreground points residing in a
    superpoint with >= 90% single-instance purity (direct measure of foreground under-segmentation!)
  - Mean superpoints per frame and runtime (ms/frame).
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from trajseg.core import SegPrediction, load_config
from trajseg.engine import build_datamodule
from trajseg.math import compute_ego_residuals
from trajseg.math.superpoints import build_geometric_superpoints
from trajseg.modeling import OGCEvalAccumulator


def _voxelize_points(pts: torch.Tensor, voxel_size: float = 0.2) -> tuple[torch.Tensor, np.ndarray]:
    """Return `(voxel_centroids [M, 3], pt_to_vox [N] int64)`."""
    coords = torch.floor(pts / voxel_size).to(torch.long)
    _, inv = torch.unique(coords, dim=0, return_inverse=True)
    m = int(inv.max().item()) + 1 if inv.numel() > 0 else 0
    sums = torch.zeros((m, 3), dtype=torch.float32, device=pts.device)
    counts = torch.zeros((m, 1), dtype=torch.float32, device=pts.device)
    sums.index_add_(0, inv, pts.float())
    counts.index_add_(0, inv, torch.ones((pts.shape[0], 1), dtype=torch.float32, device=pts.device))
    centroids = sums / counts.clamp_min(1.0)
    return centroids, inv.cpu().numpy()


def _oracle_from_superpoints(
    sp_pts: np.ndarray,
    gt_labels: np.ndarray,
    moving_mask: np.ndarray,
    min_instance_points: int = 100,
) -> tuple[torch.Tensor, float, float]:
    """Assign each superpoint its majority GT label, returning one-hot `[K, N]` mask + purity stats."""
    n = sp_pts.shape[0]
    oracle_pred = np.zeros((n,), dtype=np.int64)
    if n == 0:
        return torch.zeros((1, 0), dtype=torch.float32), 0.0, 0.0

    order = np.argsort(sp_pts, kind="mergesort")
    sorted_sp = sp_pts[order]
    splits = np.flatnonzero(np.diff(sorted_sp)) + 1
    groups = np.split(order, splits)

    gt_vals, gt_cnts = np.unique(gt_labels, return_counts=True)
    valid_fg = {
        int(v) for v, c in zip(gt_vals, gt_cnts, strict=True) if v > 0 and c >= min_instance_points
    }

    sta_total = 0
    sta_pure = 0
    fg_total = 0
    fg_pure = 0

    for g in groups:
        g_gt = gt_labels[g]
        vals, cnts = np.unique(g_gt, return_counts=True)
        maj_idx = int(np.argmax(cnts))
        maj_lbl = int(vals[maj_idx])
        purity = float(cnts[maj_idx]) / float(len(g))
        oracle_pred[g] = maj_lbl

        for idx_pt in g:
            lbl = int(gt_labels[idx_pt])
            if lbl in valid_fg:
                fg_total += 1
                is_pure = (lbl == maj_lbl) and (purity >= 0.90)
                if is_pure:
                    fg_pure += 1
                if not moving_mask[idx_pt]:
                    sta_total += 1
                    if is_pure:
                        sta_pure += 1

    # Remap unique predicted labels to compact `[0..K-1]` one-hot `[K, N]`
    uniq, inv = np.unique(oracle_pred, return_inverse=True)
    k = max(int(len(uniq)), 1)
    probs = torch.zeros((k, n), dtype=torch.float32)
    probs[torch.from_numpy(inv), torch.arange(n)] = 1.0

    return (
        probs,
        (sta_pure / max(sta_total, 1)),
        (fg_pure / max(fg_total, 1)),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="Path to AV2 seg_val directory.")
    parser.add_argument("--max_frames", type=int, default=150, help="Frames to evaluate (0 = all).")
    parser.add_argument("--voxel_size", type=float, default=0.2)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg = load_config(
        overrides=[
            f"data.val_dir={args.data_dir}",
            "training.val_batch_size=1",
            "training.num_workers=0",
        ]
    )
    dm = build_datamodule(cfg)
    dm.setup("validate")
    loader = dm.val_dataloader()
    ev = cfg.eval

    configs = [
        ("1_euc_r055", dict(mode="euclidean", r_edge=0.55)),
        ("2_euc_r040", dict(mode="euclidean", r_edge=0.40)),
        ("3_norm_cos082", dict(mode="normal", r_edge=0.55, sparse_r_edge=0.45, normal_cos_thresh=0.82)),
        ("4_lccp_r055", dict(mode="lccp", r_edge=0.55, sparse_r_edge=0.45, normal_cos_thresh=0.82, concavity_thresh=0.12, convex_allow_thresh=0.20)),
        ("5_lccp_strict", dict(mode="lccp", r_edge=0.55, sparse_r_edge=0.40, normal_cos_thresh=0.86, concavity_thresh=0.08, convex_allow_thresh=0.22)),
    ]

    accs = {name: OGCEvalAccumulator() for name, _ in configs}
    stats = {name: {"sta_pur": [], "fg_pur": [], "n_sp": [], "ms": []} for name, _ in configs}

    n_seen = 0
    for batch in loader:
        if args.max_frames > 0 and n_seen >= args.max_frames:
            break
        pts = batch.points[0][:, :3].to(args.device)
        flow = batch.flows[0].to(args.device)
        gt = batch.instance_labels[0].cpu().numpy()
        if pts.shape[0] == 0:
            continue

        ego_res = compute_ego_residuals(
            pts,
            flow,
            num_iters=ev.ego_irls_iters,
            damping=ev.ego_damping,
            downsample_ratio=ev.ego_downsample_ratio,
        )
        moving_mask = (ego_res > ev.moving_threshold).cpu().numpy()

        vox_pts, pt_to_vox = _voxelize_points(pts, voxel_size=args.voxel_size)

        for name, kw in configs:
            t0 = time.perf_counter()
            sp_vox, n_sp, _ = build_geometric_superpoints(vox_pts, **kw)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            sp_pts = sp_vox[pt_to_vox]

            probs, sta_pur, fg_pur = _oracle_from_superpoints(
                sp_pts, gt, moving_mask, min_instance_points=ev.min_instance_points
            )
            pred = SegPrediction(
                mask_logits=[probs.to(args.device)],
                pred_masks=[probs.to(args.device)],
                valid_masks=[torch.ones((pts.shape[0],), dtype=torch.bool, device=args.device)],
                voxel_points=None,
                voxel_pred_masks=None,
                point_to_voxel=None,
                valid_point_idxes=None,
            )
            accs[name].update(
                pred,
                batch.to(args.device),
                motion_threshold=ev.moving_threshold,
                ego_irls_iters=ev.ego_irls_iters,
                ego_damping=ev.ego_damping,
                ego_downsample=ev.ego_downsample_ratio,
                min_points=ev.min_instance_points,
            )
            stats[name]["sta_pur"].append(sta_pur)
            stats[name]["fg_pur"].append(fg_pur)
            stats[name]["n_sp"].append(n_sp)
            stats[name]["ms"].append(dt_ms)

        n_seen += 1
        if n_seen % 50 == 0:
            print(f"[progress] evaluated {n_seen} frames...", flush=True)

    print(f"\n=== SUPERPOINT ORACLE BENCHMARK ({n_seen} AV2 seg_val frames, vox={args.voxel_size}m) ===")
    print(
        f"{'Mode':16s} | {'mIoU':>6s} | {'mov':>6s} | {'sta':>6s} | {'Rec50':>6s} | "
        f"{'PQ50':>6s} | {'RI':>6s} | {'StaPur':>6s} | {'FgPur':>6s} | {'#SP':>6s} | {'ms/f':>6s}"
    )
    print("-" * 106)
    for name, _ in configs:
        m = accs[name].compute()
        s = stats[name]
        print(
            f"{name:16s} | {m['val/miou']:6.4f} | {m['val/miou_moving']:6.4f} | {m['val/miou_static']:6.4f} | "
            f"{m['val/recall']:6.4f} | {m['val/pq']:6.4f} | {m['val/ri']:6.4f} | "
            f"{np.mean(s['sta_pur']):6.4f} | {np.mean(s['fg_pur']):6.4f} | "
            f"{np.mean(s['n_sp']):6.1f} | {np.mean(s['ms']):6.1f}"
        )


if __name__ == "__main__":
    main()
