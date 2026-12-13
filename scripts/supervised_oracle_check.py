"""Supervised Hungarian-matched Cross-Entropy oracle check for DeltaFlowSeg on AV2 seg_val.

Splits the 150 labeled AV2 `seg_val` scenes cleanly 80/20 at the *scene* level (120 train scenes,
30 held-out val scenes, zero cross-frame leakage) and trains the exact `DeltaFlowSeg` architecture
using instance-balanced Hungarian-matched Cross-Entropy to measure the network's supervised upper bound.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from trajseg.core import PointBatch, load_config
from trajseg.engine import RigidAugment3DDataset, SegValDataset, build_model, collate_point_batch
from trajseg.modeling import OGCEvalAccumulator, PointSmoothLoss


def hungarian_balanced_ce_loss(
    pred_logits_list: list[torch.Tensor],
    pred_probs_list: list[torch.Tensor],
    valid_masks_list: list[torch.Tensor],
    batch: PointBatch,
    min_points: int = 100,
    dice_weight: float = 0.0,
    point_ce_weight: float = 0.0,
    unmatched_mass_weight: float = 0.0,
) -> tuple[torch.Tensor, float]:
    """Compute per-instance balanced Hungarian-matched Cross-Entropy (+ optional Soft-Dice) over valid eval points."""
    assert batch.instance_labels is not None
    device = pred_logits_list[0].device
    losses: list[torch.Tensor] = []
    matched_counts: list[int] = []

    with torch.amp.autocast(device_type=device.type, enabled=False):
        for b in range(len(pred_logits_list)):
            logits = pred_logits_list[b].float()  # [K, N]
            probs_grad = F.softmax(logits, dim=0)  # [K, N]
            probs = pred_probs_list[b].detach().float()  # [K, N]
            valid = valid_masks_list[b].bool()
            if batch.eval_masks is not None:
                valid = valid & batch.eval_masks[b].to(device).bool()
            gt = batch.instance_labels[b].to(device).long()

            logits_v = logits[:, valid]  # [K, N_v]
            probs_v = probs[:, valid]  # [K, N_v]
            probs_grad_v = probs_grad[:, valid]  # [K, N_v]
            gt_v = gt[valid]  # [N_v]
            n_v = int(gt_v.shape[0])
            k_slots = int(logits_v.shape[0])
            if n_v < 4:
                losses.append(logits.sum() * 0.0)
                continue

            uniq_ids, counts = torch.unique(gt_v, return_counts=True)
            keep = counts >= min_points
            uniq_ids = uniq_ids[keep]
            counts = counts[keep]
            if uniq_ids.numel() == 0:
                losses.append(logits.sum() * 0.0)
                continue

            # If a rare frame has > K valid GT instances, keep top-K by point count
            if uniq_ids.numel() > k_slots:
                top_order = torch.argsort(counts, descending=True)[:k_slots]
                uniq_ids = uniq_ids[top_order]

            g_cnt = int(uniq_ids.numel())
            # Fast O(N) vectorized Soft-Dice Hungarian matching (avoids dense [G, N] float allocation)
            gt_local = torch.full((n_v,), -1, dtype=torch.long, device=device)
            for idx_g, uid in enumerate(uniq_ids):
                gt_local[gt_v == uid] = idx_g
            in_gt = gt_local >= 0
            with torch.no_grad():
                inter = torch.zeros((g_cnt, k_slots), dtype=torch.float32, device=device)
                inter.index_add_(0, gt_local[in_gt], probs_v[:, in_gt].transpose(0, 1))
                gt_counts_f = counts[:g_cnt].float().unsqueeze(1) if uniq_ids.numel() == counts.numel() else torch.bincount(gt_local[in_gt], minlength=g_cnt).float().unsqueeze(1)
                denom = gt_counts_f + probs_v.sum(dim=1).unsqueeze(0)
                dice = (2.0 * inter) / denom.clamp_min(1.0)
                cost = (-dice).cpu().numpy()
                row_ind, col_ind = linear_sum_assignment(cost)

            target = torch.full((n_v,), -100, dtype=torch.long, device=device)
            col_for_g = torch.full((g_cnt,), -1, dtype=torch.long, device=device)
            for r, c in zip(row_ind, col_ind, strict=True):
                col_for_g[int(r)] = int(c)
            target[in_gt] = col_for_g[gt_local[in_gt]]

            ce_per_pt = F.cross_entropy(
                logits_v.transpose(0, 1), target, ignore_index=-100, reduction="none"
            )
            ce_sum_g = torch.zeros((g_cnt,), dtype=torch.float32, device=device)
            ce_sum_g.index_add_(0, gt_local[in_gt], ce_per_pt[in_gt])
            g_cnts = torch.bincount(gt_local[in_gt], minlength=g_cnt).float().clamp_min(1.0)
            sample_loss = (ce_sum_g / g_cnts).mean()

            if point_ce_weight > 0.0:
                # Standard point-wise CE over evaluated GT points keeps background (45k pts) from
                # having 300x weaker unmatched-slot suppression than 150-pt foreground cars.
                sample_loss = sample_loss + point_ce_weight * ce_per_pt[in_gt].mean()

            if dice_weight > 0.0:
                # Vectorized per-instance Soft-Dice loss strictly over evaluated (`in_gt`) points
                # so matched slots are never penalized for covering `< min_points` ignored GT objects.
                inter_grad = torch.zeros((g_cnt,), dtype=torch.float32, device=device)
                matched_probs = probs_grad_v[
                    col_for_g[gt_local[in_gt]], torch.nonzero(in_gt, as_tuple=False).squeeze(-1)
                ]
                inter_grad.index_add_(0, gt_local[in_gt], matched_probs)
                pred_mass_g = probs_grad_v[col_for_g][:, in_gt].sum(dim=1)
                dice_g = (2.0 * inter_grad + 1.0) / (pred_mass_g + g_cnts + 1.0)
                sample_loss = sample_loss + dice_weight * (1.0 - dice_g).mean()

            if unmatched_mass_weight > 0.0 and g_cnt < k_slots:
                # Class-agnostic dual of Mask2Former's no-object (empty-slot) loss:
                # penalize log(1 + M_u) false-positive point mass on unmatched queries so unused
                # slots turn off their dynamic bias cleanly instead of claiming 1-50 stray speckles.
                matched_mask = torch.zeros((k_slots,), dtype=torch.bool, device=device)
                matched_mask[col_for_g] = True
                unmatched_probs = probs_grad_v[~matched_mask][:, in_gt]  # [K - G, N_in_gt]
                unmatched_mass = unmatched_probs.sum(dim=1)
                sample_loss = sample_loss + unmatched_mass_weight * torch.log1p(unmatched_mass).mean()

            losses.append(sample_loss)
            matched_counts.append(g_cnt)

    mean_loss = torch.stack(losses).mean()
    mean_g = float(np.mean(matched_counts)) if matched_counts else 0.0
    return mean_loss, mean_g


def _upsample_aux_voxel_logits(
    aux_v_logits: list[torch.Tensor],
    pred_valid_point_idxes: list[torch.Tensor],
    pred_point_to_voxel: list[torch.Tensor],
    batch: PointBatch,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Upsample per-voxel auxiliary logits `[K, V_b]` to full-point tensors `[K, N_b]`."""
    out_logits: list[torch.Tensor] = []
    out_probs: list[torch.Tensor] = []
    for b, v_lg in enumerate(aux_v_logits):
        n_orig = batch.points[b].shape[0]
        k_slots = v_lg.shape[0]
        full_lg = torch.zeros((k_slots, n_orig), dtype=torch.float32, device=v_lg.device)
        if v_lg.shape[1] > 0:
            full_lg[:, pred_valid_point_idxes[b]] = v_lg[:, pred_point_to_voxel[b]]
        out_logits.append(full_lg)
        out_probs.append(F.softmax(full_lg.detach(), dim=0))
    return out_logits, out_probs


def split_dataset_by_scene(
    dataset: SegValDataset, train_ratio: float = 0.8
) -> tuple[Subset, Subset, int, int]:
    """Deterministic scene-level split so train and val share ZERO driving sequences."""
    scene_names = sorted({Path(fp).stem for fp, _ in dataset.items})
    n_train_scenes = max(1, int(round(len(scene_names) * train_ratio)))
    train_scenes = set(scene_names[:n_train_scenes])

    train_idx = [i for i, (fp, _) in enumerate(dataset.items) if Path(fp).stem in train_scenes]
    val_idx = [i for i, (fp, _) in enumerate(dataset.items) if Path(fp).stem not in train_scenes]
    return Subset(dataset, train_idx), Subset(dataset, val_idx), n_train_scenes, len(scene_names) - n_train_scenes


def main() -> None:
    parser = argparse.ArgumentParser(description="Supervised Cross-Entropy oracle check for DeltaFlowSeg.")
    parser.add_argument("--val_dir", type=str, required=True)
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--backbone_lr", type=float, default=None, help="Optional separate LR for pc2voxel+backbone")
    parser.add_argument("--num_workers", type=int, default=6)
    parser.add_argument("--aux_weight", type=float, default=0.5, help="Mean weight for Mask3D intermediate aux layers")
    parser.add_argument("--dice_weight", type=float, default=0.0, help="Optional Soft-Dice weight added to CE")
    parser.add_argument("--point_ce_weight", type=float, default=0.0, help="Optional global point-wise CE weight")
    parser.add_argument("--unmatched_mass_weight", type=float, default=0.0, help="Optional log(1+mass) empty-slot sparsity weight on unmatched slots")
    parser.add_argument("--unmatched_warmup_epochs", type=float, default=1.5, help="Linear warmup epochs for unmatched_mass_weight")
    parser.add_argument("--augment3d", action="store_true", help="Enable 3D rigid flip/Z-rot/scale/trans augmentation on train split")
    parser.add_argument("--aug_rot_deg", type=float, default=30.0, help="Max Z-axis rotation angle in degrees when --augment3d is set")
    parser.add_argument("--aug_flip_x", action="store_true", help="Also flip ego forward/backward X axis (off by default for outdoor driving)")
    parser.add_argument("--point_smooth_weight", type=float, default=0.0, help="Optional voxel PointSmoothLoss weight")
    parser.add_argument("--point_smooth_warmup_epochs", type=float, default=1.0, help="Linear warmup epochs for PointSmoothLoss")
    parser.add_argument("--point_smooth_max_voxels", type=int, default=12288, help="Max voxels per sample for KNN smoothness")
    parser.add_argument("--knn_backend", type=str, default="chunked", help="KNN backend for PointSmoothLoss ('chunked' or 'keops')")
    parser.add_argument("--override", action="append", default=[], help="OmegaConf dotlist override(s)")
    args = parser.parse_args()

    cfg = load_config(
        "configs/default.yaml",
        overrides=[
            f"data.val_dir={args.val_dir}",
            f"training.batch_size={args.batch_size}",
            f"training.val_batch_size={args.batch_size}",
            f"training.num_workers={args.num_workers}",
            *args.override,
        ],
    )
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda")

    full_ds = SegValDataset(
        data_dir=cfg.data.val_dir,
        point_cloud_range=cfg.data.point_cloud_range,
        h5_cache_size=cfg.data.h5_cache_size,
        remove_ground=cfg.data.remove_ground,
        ground_sensor_height=cfg.data.ground_sensor_height,
    )
    train_ds_raw, val_ds, n_tr_sc, n_va_sc = split_dataset_by_scene(full_ds, train_ratio=0.8)
    train_ds = (
        RigidAugment3DDataset(
            train_ds_raw,
            flip_xy=args.aug_flip_x,
            flip_y=True,
            rot_z_rad=math.radians(args.aug_rot_deg),
        )
        if args.augment3d
        else train_ds_raw
    )
    print(
        f"[Oracle CE] Split {len(full_ds)} frames: train={len(train_ds)} "
        f"({n_tr_sc} scenes, aug3d={args.augment3d}, rot_deg={args.aug_rot_deg if args.augment3d else 0.0}), "
        f"val={len(val_ds)} ({n_va_sc} held-out scenes)",
        flush=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
        pin_memory=True,
        collate_fn=collate_point_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=8,
        shuffle=False,
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
        pin_memory=True,
        collate_fn=collate_point_batch,
    )

    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"[Oracle CE] Model: head={cfg.model.head_type} backbone={cfg.model.backbone} "
        f"vfe={cfg.model.vfe_mode}x{cfg.model.vfe_layers} bn_attn={cfg.model.bottleneck_attn} "
        f"query_init={cfg.model.query_init} masked_attn={cfg.model.masked_attention} "
        f"mask_head={cfg.model.mask_head_type} layers={cfg.model.n_transformer_layer} "
        f"planes={cfg.model.planes} num_layer={cfg.model.num_layer} mask_dim={cfg.model.mask_embed_dim} params={n_params:.2f}M "
        f"lr={args.lr} backbone_lr={args.backbone_lr or args.lr} aux_w={args.aux_weight} "
        f"dice_w={args.dice_weight} pt_ce_w={args.point_ce_weight} um_w={args.unmatched_mass_weight} ps_w={args.point_smooth_weight}",
        flush=True,
    )
    ps_cfg = cfg.loss.point_smooth
    point_smooth_fn: PointSmoothLoss | None = (
        PointSmoothLoss(
            w_knn=ps_cfg.w_knn,
            w_ball_q=ps_cfg.w_ball_q,
            knn_backend=args.knn_backend,
            max_points=args.point_smooth_max_voxels if args.point_smooth_max_voxels > 0 else None,
            knn_loss_params=asdict(ps_cfg.knn_loss_params),
            ball_q_loss_params=asdict(ps_cfg.ball_q_loss_params),
        ).to(device)
        if args.point_smooth_weight > 0.0
        else None
    )
    ps_warmup_steps = max(1, int(args.point_smooth_warmup_epochs * len(train_loader)))
    um_warmup_steps = max(1, int(args.unmatched_warmup_epochs * len(train_loader)))
    if args.backbone_lr is not None:
        bb_params = [p for n, p in model.named_parameters() if p.requires_grad and (n.startswith("backbone.") or n.startswith("pc2voxel."))]
        head_params = [p for n, p in model.named_parameters() if p.requires_grad and not (n.startswith("backbone.") or n.startswith("pc2voxel."))]
        optimizer = torch.optim.AdamW(
            [{"params": bb_params, "lr": args.backbone_lr}, {"params": head_params, "lr": args.lr}],
            weight_decay=cfg.training.weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=cfg.training.weight_decay)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = min((step - warmup_steps) / float(max(total_steps - warmup_steps, 1)), 1.0)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    log_dir = os.path.join(args.run_dir, "logs")
    ckpt_dir = os.path.join(args.run_dir, "checkpoints")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)

    ev_cfg = cfg.eval
    global_step = 0
    best_miou = -1.0

    for epoch in range(args.epochs):
        model.train()
        t_ep = time.perf_counter()
        ep_losses: list[float] = []
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            um_ramp = (
                min(1.0, float(global_step + 1) / float(um_warmup_steps))
                if args.unmatched_warmup_epochs > 0.0
                else 1.0
            )
            um_w_eff = args.unmatched_mass_weight * um_ramp
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(batch)
                loss, mean_g = hungarian_balanced_ce_loss(
                    pred.mask_logits,
                    pred.pred_masks,
                    pred.valid_masks,
                    batch,
                    min_points=ev_cfg.min_instance_points,
                    dice_weight=args.dice_weight,
                    point_ce_weight=args.point_ce_weight,
                    unmatched_mass_weight=um_w_eff,
                )
                if args.aux_weight > 0.0 and pred.aux_voxel_logits:
                    # Supervise the end of cycle 1 (mid-layer) + pre-final layer to keep deep supervision
                    # without running 5x redundant CPU Hungarian matching loops per batch.
                    n_aux = len(pred.aux_voxel_logits)
                    sel_idx = sorted({n_aux // 2, n_aux - 1})
                    aux_losses: list[torch.Tensor] = []
                    for idx_a in sel_idx:
                        aux_v_lg = pred.aux_voxel_logits[idx_a]
                        aux_full_lg, aux_full_pr = _upsample_aux_voxel_logits(
                            aux_v_lg, pred.valid_point_idxes, pred.point_to_voxel, batch
                        )
                        al, _ = hungarian_balanced_ce_loss(
                            aux_full_lg,
                            aux_full_pr,
                            pred.valid_masks,
                            batch,
                            min_points=ev_cfg.min_instance_points,
                            dice_weight=args.dice_weight,
                            point_ce_weight=args.point_ce_weight,
                            unmatched_mass_weight=um_w_eff,
                        )
                        aux_losses.append(al)
                    loss = loss + args.aux_weight * torch.stack(aux_losses).mean()
                ps_val = 0.0
                if point_smooth_fn is not None:
                    ps_ramp = (
                        min(1.0, float(global_step + 1) / float(ps_warmup_steps))
                        if args.point_smooth_warmup_epochs > 0.0
                        else 1.0
                    )
                    ps_loss = point_smooth_fn(pred.voxel_points, pred.voxel_pred_masks)
                    ps_val = float(ps_loss.detach().item())
                    loss = loss + (args.point_smooth_weight * ps_ramp) * ps_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.gradient_clip_val)
            optimizer.step()
            scheduler.step()

            lv = float(loss.detach().item())
            ep_losses.append(lv)
            if global_step % 10 == 0:
                writer.add_scalar("train/ce_loss_step", lv, global_step)
                writer.add_scalar("train/matched_gt_count", mean_g, global_step)
                writer.add_scalar("lr-AdamW", optimizer.param_groups[0]["lr"], global_step)
                if point_smooth_fn is not None:
                    writer.add_scalar("train/point_smooth_step", ps_val, global_step)
            global_step += 1

        # Full held-out validation on all 30 unseen scenes
        model.eval()
        ogc_eval = OGCEvalAccumulator()
        val_losses: list[float] = []
        active_counts: list[float] = []
        with torch.no_grad():
            for vb in val_loader:
                vb = vb.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    vpred = model(vb)
                    vloss, _ = hungarian_balanced_ce_loss(
                        vpred.mask_logits,
                        vpred.pred_masks,
                        vpred.valid_masks,
                        vb,
                        min_points=ev_cfg.min_instance_points,
                    )
                val_losses.append(float(vloss.item()))
                for pm in vpred.voxel_pred_masks:
                    if pm.shape[1] > 0:
                        cnt = int((pm.argmax(dim=0).bincount(minlength=pm.shape[0]) >= 100).sum().item())
                        active_counts.append(float(cnt))
                ogc_eval.update(
                    vpred,
                    vb,
                    motion_threshold=ev_cfg.moving_threshold,
                    ego_irls_iters=ev_cfg.ego_irls_iters,
                    ego_damping=ev_cfg.ego_damping,
                    ego_downsample=ev_cfg.ego_downsample_ratio,
                    min_points=ev_cfg.min_instance_points,
                )

        metrics = ogc_eval.compute()
        val_ce = float(np.mean(val_losses))
        act_cnt = float(np.mean(active_counts)) if active_counts else 0.0
        writer.add_scalar("val/ce_loss", val_ce, global_step)
        writer.add_scalar("val/active_slot_count", act_cnt, global_step)
        for k, v in metrics.items():
            writer.add_scalar(f"val/{k}", v, global_step)
        writer.flush()

        dt = time.perf_counter() - t_ep
        print(
            f"[Epoch {epoch + 1:02d}/{args.epochs} | step={global_step:4d} | {dt:.0f}s] "
            f"tr_ce={np.mean(ep_losses):.4f} val_ce={val_ce:.4f} | "
            f"miou={metrics.get('miou', 0.0):.4f} mov={metrics.get('miou_moving', 0.0):.4f} "
            f"sta={metrics.get('miou_static', 0.0):.4f} ap={metrics.get('ap', 0.0):.4f} "
            f"pq={metrics.get('pq', 0.0):.4f} f1={metrics.get('f1', 0.0):.4f} "
            f"prec={metrics.get('precision', 0.0):.4f} rec={metrics.get('recall', 0.0):.4f} "
            f"ri={metrics.get('ri', 0.0):.4f} act={act_cnt:.1f}",
            flush=True,
        )
        if metrics.get("miou", -1.0) > best_miou:
            best_miou = float(metrics["miou"])
            torch.save(
                {"epoch": epoch + 1, "global_step": global_step, "state_dict": model.state_dict(), "metrics": metrics},
                os.path.join(ckpt_dir, "best_oracle.pt"),
            )

    writer.close()
    print(f"[Oracle CE] Done! Best held-out val/miou = {best_miou:.4f}", flush=True)


if __name__ == "__main__":
    main()
