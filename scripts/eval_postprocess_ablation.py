"""Restrained, physically-principled post-processing ablation on full 150-scene AV2 `seg_val`.

Evaluates a single trained self-supervised checkpoint (`EXP023`) in ONE forward pass across all
4,680 `seg_val` frames under 4 progressive, zero-GT-leakage rules using ONLY `(pc, flow)`:
  0. `raw`: Unmodified network `pred_masks`.
  1. `static_macro_slot`: Merge kinematically static slots (`median(ego_res) < 0.05m`) whose
     robust 5%-95% XY span exceeds `max_fg_span_m` (16.0m, larger than any rigid vehicle) into `slot_bg`.
  2. `static_macro_plus_speckle`: Rule 1 + reassign tiny non-ground fragments (`< 50` pts) to
     their next-highest-probability surviving slot (eliminates empty-slot boundary speckles).
  3. `static_cc_macro`: Build 3D `0.55m` connected components on static non-ground voxels; any
     continuous static structure (e.g. a 40m building wall split into five 8m Voronoi slots)
     with robust XY span `> 16.0m` is merged into `slot_bg`, plus `< 50`-pt speckle reassignment.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from trajseg.core import PointBatch, SegPrediction, load_config, load_config_from_dict
from trajseg.engine import SegmentationTask, build_datamodule
from trajseg.math import compute_ego_residuals, radius_knn_batch
from trajseg.modeling import OGCEvalAccumulator


def _robust_xy_span(xyz: torch.Tensor) -> float:
    if xyz.shape[0] < 10:
        return 0.0
    q = torch.quantile(xyz[:, :2], torch.tensor([0.05, 0.95], device=xyz.device), dim=0)
    dx = float((q[1, 0] - q[0, 0]).item())
    dy = float((q[1, 1] - q[0, 1]).item())
    return float(np.hypot(dx, dy))


def _reassign_masks_from_labels(
    orig_probs: torch.Tensor,
    new_argmax: torch.Tensor,
    surviving_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build clean panoptic probability tensor `[K, N]` preserving per-point confidence ranking."""
    k_slots, n_pts = orig_probs.shape
    max_conf = orig_probs.max(dim=0).values  # [N]
    if surviving_mask is not None and bool(surviving_mask.any().item()):
        masked_probs = orig_probs.clone()
        masked_probs[~surviving_mask] = -1.0
        fallback_slot = masked_probs.argmax(dim=0)
        final_labels = torch.where(surviving_mask[new_argmax], new_argmax, fallback_slot)
    else:
        final_labels = new_argmax

    # Place original peak confidence on assigned slot and tiny residual elsewhere so argmax == final_labels
    # while AP confidence ordering uses genuine network probability confidence.
    out = torch.full((k_slots, n_pts), 1e-6, dtype=torch.float32, device=orig_probs.device)
    out.scatter_(0, final_labels.unsqueeze(0), max_conf.clamp_min(1e-3).unsqueeze(0))
    return out


@torch.no_grad()
def apply_restrained_postprocess(
    pred: SegPrediction,
    batch: PointBatch,
    *,
    motion_threshold: float = 0.05,
    max_fg_span_m: float = 16.0,
    min_speckle_pts: int = 50,
    cc_radius_m: float = 0.55,
) -> dict[str, list[torch.Tensor]]:
    assert batch.flows is not None
    bsz = batch.batch_size
    out_r1: list[torch.Tensor] = []
    out_r2: list[torch.Tensor] = []
    out_r3: list[torch.Tensor] = []

    for b in range(bsz):
        probs = pred.pred_masks[b].float()  # [K, N]
        pc = batch.points[b].float()        # [N, 3]
        flow = batch.flows[b].float()       # [N, 3]
        valid_ng = pred.valid_masks[b].bool()  # True on non-ground in-range points!
        k_slots, n_pts = probs.shape

        ego_res = compute_ego_residuals(
            pc,
            flow,
            num_iters=4,
            huber_delta=motion_threshold,
            damping=1e-3,
            downsample_ratio=4,
        )
        labels0 = probs.argmax(dim=0)  # [N]
        # Background anchor slot = dominant slot (already holds ground points when remove_ground=True)
        bg_slot = int(probs.mean(dim=1).argmax().item())

        # --- Rule 1: Merge kinematically static slots with robust XY span > max_fg_span_m ---
        labels_r1 = labels0.clone()
        ng_labels = labels0[valid_ng]
        ng_pc = pc[valid_ng]
        ng_res = ego_res[valid_ng]

        active_slots, slot_counts_ng = torch.unique(ng_labels, return_counts=True)
        merged_to_bg = torch.zeros((k_slots,), dtype=torch.bool, device=probs.device)
        for s_t, cnt_t in zip(active_slots.tolist(), slot_counts_ng.tolist(), strict=True):
            s_id = int(s_t)
            if s_id == bg_slot or cnt_t < 20:
                continue
            m_s = ng_labels == s_id
            med_res = float(torch.median(ng_res[m_s]).item())
            if med_res < motion_threshold and _robust_xy_span(ng_pc[m_s]) > max_fg_span_m:
                merged_to_bg[s_id] = True

        if bool(merged_to_bg.any().item()):
            labels_r1 = torch.where(merged_to_bg[labels_r1], bg_slot, labels_r1)
        out_r1.append(_reassign_masks_from_labels(probs, labels_r1))

        # --- Rule 2: Rule 1 + absorb tiny non-ground fragments (< min_speckle_pts) ---
        ng_labels_r1 = labels_r1[valid_ng]
        ng_bincount = torch.bincount(ng_labels_r1, minlength=k_slots)
        surviving_r2 = (ng_bincount >= min_speckle_pts) | (
            torch.arange(k_slots, device=probs.device) == bg_slot
        )
        out_r2.append(_reassign_masks_from_labels(probs, labels_r1, surviving_mask=surviving_r2))

        # --- Rule 3: 3D Connected-Component Macro-Background on static non-ground voxels ---
        labels_r3 = labels_r1.clone()
        v_pts = pred.voxel_points[b].float()  # [V, 3]
        p2v = pred.point_to_voxel[b]          # [M_ng]
        valid_pt_idx = pred.valid_point_idxes[b]  # [M_ng]
        num_v = int(v_pts.shape[0])

        if num_v >= 16 and valid_pt_idx.numel() > 0:
            # Per-voxel median/mean ego residual
            v_res_sum = torch.zeros((num_v,), dtype=torch.float32, device=probs.device)
            v_cnt = torch.zeros((num_v,), dtype=torch.float32, device=probs.device)
            pt_res = ego_res[valid_pt_idx]
            finite_r = torch.isfinite(pt_res)
            v_res_sum.index_add_(0, p2v[finite_r], pt_res[finite_r])
            v_cnt.index_add_(0, p2v[finite_r], torch.ones_like(pt_res[finite_r]))
            v_res = v_res_sum / v_cnt.clamp_min(1.0)

            static_v_mask = v_res < motion_threshold
            static_v_idx = torch.nonzero(static_v_mask, as_tuple=False).squeeze(-1)
            n_sv = int(static_v_idx.numel())
            if n_sv >= 32:
                sv_pts = v_pts[static_v_idx]
                d_sv, i_sv = radius_knn_batch([sv_pts], k=12, max_radius=cc_radius_m)
                valid_e = torch.isfinite(d_sv) & (d_sv <= cc_radius_m)
                src_rows = (
                    torch.arange(n_sv, device=probs.device, dtype=torch.long)
                    .unsqueeze(1)
                    .expand_as(i_sv)[valid_e]
                    .cpu()
                    .numpy()
                )
                dst_cols = i_sv[valid_e].cpu().numpy()
                adj = csr_matrix(
                    (np.ones(len(src_rows), dtype=np.uint8), (src_rows, dst_cols)),
                    shape=(n_sv, n_sv),
                )
                n_comp, comp_ids_np = connected_components(adj, directed=False)
                comp_ids = torch.from_numpy(comp_ids_np).to(device=probs.device, dtype=torch.long)
                comp_counts = torch.bincount(comp_ids, minlength=n_comp)
                # Only inspect components large enough to possibly span > max_fg_span_m (>= 80 voxels)
                big_comps = torch.nonzero(comp_counts >= 80, as_tuple=False).squeeze(-1).tolist()
                macro_bg_sv = torch.zeros((n_sv,), dtype=torch.bool, device=probs.device)
                for cid in big_comps:
                    c_m = comp_ids == int(cid)
                    if _robust_xy_span(sv_pts[c_m]) > max_fg_span_m:
                        macro_bg_sv |= c_m

                if bool(macro_bg_sv.any().item()):
                    macro_bg_vox = torch.zeros((num_v,), dtype=torch.bool, device=probs.device)
                    macro_bg_vox[static_v_idx[macro_bg_sv]] = True
                    pt_is_macro_bg = macro_bg_vox[p2v]
                    labels_r3[valid_pt_idx[pt_is_macro_bg]] = bg_slot

        ng_labels_r3 = labels_r3[valid_ng]
        ng_bc3 = torch.bincount(ng_labels_r3, minlength=k_slots)
        surviving_r3 = (ng_bc3 >= min_speckle_pts) | (
            torch.arange(k_slots, device=probs.device) == bg_slot
        )
        out_r3.append(_reassign_masks_from_labels(probs, labels_r3, surviving_mask=surviving_r3))

    return {
        "r1_static_macro_slot": out_r1,
        "r2_plus_speckle50": out_r2,
        "r3_static_3d_cc_macro": out_r3,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_fg_span_m", type=float, default=16.0)
    parser.add_argument("--min_speckle_pts", type=int, default=50)
    parser.add_argument("--cc_radius_m", type=float, default=0.55)
    args = parser.parse_args()

    ckpt_meta = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved_cfg = ckpt_meta.get("hyper_parameters", {}).get("config")
    config = (
        load_config_from_dict(saved_cfg, overrides=["training.num_workers=8"])
        if isinstance(saved_cfg, dict)
        else load_config(overrides=["training.num_workers=8"])
    )
    config.data.val_dir = args.data_dir
    config.training.val_batch_size = args.batch_size

    task = SegmentationTask.load_from_checkpoint(args.checkpoint, config=config).cuda().eval()
    dm = build_datamodule(config)
    dm.setup("validate")
    loader = dm.val_dataloader()

    accs = {
        "0_raw_network": OGCEvalAccumulator(),
        "1_static_macro_slot_16m": OGCEvalAccumulator(),
        "2_plus_speckle_50pt": OGCEvalAccumulator(),
        "3_static_3d_cc_macro_16m": OGCEvalAccumulator(),
    }
    ev = config.eval
    t0 = time.time()

    with torch.no_grad():
        for b_idx, batch in enumerate(loader):
            batch = batch.to("cuda")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = task.model(batch)
            accs["0_raw_network"].update(
                pred,
                batch,
                motion_threshold=ev.moving_threshold,
                ego_irls_iters=ev.ego_irls_iters,
                ego_damping=ev.ego_damping,
                ego_downsample=ev.ego_downsample_ratio,
                min_points=ev.min_instance_points,
            )
            pp = apply_restrained_postprocess(
                pred,
                batch,
                motion_threshold=ev.moving_threshold,
                max_fg_span_m=args.max_fg_span_m,
                min_speckle_pts=args.min_speckle_pts,
                cc_radius_m=args.cc_radius_m,
            )
            for key_acc, key_pp in (
                ("1_static_macro_slot_16m", "r1_static_macro_slot"),
                ("2_plus_speckle_50pt", "r2_plus_speckle50"),
                ("3_static_3d_cc_macro_16m", "r3_static_3d_cc_macro"),
            ):
                pred_pp = SegPrediction(
                    mask_logits=pred.mask_logits,
                    pred_masks=pp[key_pp],
                    valid_masks=pred.valid_masks,
                    voxel_points=pred.voxel_points,
                    voxel_pred_masks=pred.voxel_pred_masks,
                    point_to_voxel=pred.point_to_voxel,
                    valid_point_idxes=pred.valid_point_idxes,
                )
                accs[key_acc].update(
                    pred_pp,
                    batch,
                    motion_threshold=ev.moving_threshold,
                    ego_irls_iters=ev.ego_irls_iters,
                    ego_damping=ev.ego_damping,
                    ego_downsample=ev.ego_downsample_ratio,
                    min_points=ev.min_instance_points,
                )
            if (b_idx + 1) % 50 == 0:
                print(f"[{b_idx + 1}/{len(loader)}] elapsed={time.time() - t0:.1f}s", flush=True)

    print(f"\n=== FULL 150-SCENE (4,680 FRAMES) RESTRAINED POST-PROCESSING ABLATION ({time.time()-t0:.1f}s) ===")
    for name, acc in accs.items():
        m = acc.compute()
        print(
            f"{name:28s} | mIoU={m['miou']:.4f} mov={m['miou_moving']:.4f} sta={m['miou_static']:.4f} "
            f"| PQ50={m['pq']:.4f} F150={m['f1']:.4f} Prec50={m['precision']:.4f} Rec50={m['recall']:.4f} "
            f"| AP={m['ap']:.4f} RI={m['ri']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
