"""Exact voxel-compressed Hungarian-matched instance Cross-Entropy + empty-slot sparsity loss.

Mathematically identical to full point-level Hungarian-matched Cross-Entropy, Soft-Dice, global
point-wise Cross-Entropy, and class-agnostic `log(1 + unmatched_mass)` empty-slot regularization
(`EXP020`), while operating directly on `[K, V_b]` voxel logits weighted by exact per-(voxel, GT)
point counts `[V_b, G_b]` (`~13x` less memory and `1` batched CPU Hungarian transfer per head).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import Tensor

from trajseg.core import PointBatch, SegPrediction


@dataclass(frozen=True)
class _SampleGTStats:
    """Precomputed per-sample GT point counts projected onto occupied voxels (or points)."""

    sample_idx: int
    g_cnt: int
    g_cnts: Tensor          # [G_b] float32 point counts per valid GT instance
    gt_vox_counts: Tensor   # [V_b, G_b] float32 exact point count of instance g in voxel v
    vox_total_cnt: Tensor   # [V_b] float32 total valid points in voxel v
    vox_ingt_cnt: Tensor    # [V_b] float32 total evaluated (`in_gt`) points in voxel v


class SupervisedHungarianLoss(nn.Module):
    """Class-agnostic Hungarian-matched instance segmentation loss (`CE + point_CE + Dice + log1p(empty)`)."""

    def __init__(
        self,
        min_points: int = 100,
        point_ce_weight: float = 0.8,
        dice_weight: float = 0.0,
        aux_weight: float = 0.5,
        unmatched_mass_weight: float = 0.10,
        unmatched_warmup_steps: int = 1500,
    ) -> None:
        super().__init__()
        self.min_points = int(min_points)
        self.point_ce_weight = float(point_ce_weight)
        self.dice_weight = float(dice_weight)
        self.aux_weight = float(aux_weight)
        self.unmatched_mass_weight = float(unmatched_mass_weight)
        self.unmatched_warmup_steps = int(unmatched_warmup_steps)

    def effective_unmatched_weight(self, step: int) -> float:
        if self.unmatched_mass_weight <= 0.0:
            return 0.0
        if self.unmatched_warmup_steps <= 0 or step >= self.unmatched_warmup_steps:
            return self.unmatched_mass_weight
        return self.unmatched_mass_weight * (float(step + 1) / float(self.unmatched_warmup_steps))

    @torch.no_grad()
    def _precompute_voxel_gt_stats(
        self,
        pred: SegPrediction,
        batch: PointBatch,
        *,
        k_slots: int,
        use_voxels: bool,
    ) -> list[_SampleGTStats]:
        assert batch.instance_labels is not None
        device = pred.pred_masks[0].device
        stats: list[_SampleGTStats] = []

        for b in range(batch.batch_size):
            gt_full = batch.instance_labels[b].to(device=device, dtype=torch.long)
            if use_voxels:
                assert pred.voxel_logits is not None
                num_v = int(pred.voxel_logits[b].shape[1])
                if num_v == 0:
                    continue
                valid_pt_idx = pred.valid_point_idxes[b]
                p2v = pred.point_to_voxel[b]
                if batch.eval_masks is not None:
                    ev = batch.eval_masks[b].to(device=device, dtype=torch.bool).view(-1)
                    keep_ev = ev[valid_pt_idx]
                    valid_pt_idx = valid_pt_idx[keep_ev]
                    p2v = p2v[keep_ev]
                gt_v = gt_full[valid_pt_idx]
                site_idx = p2v
                num_sites = num_v
            else:
                valid = pred.valid_masks[b].bool()
                if batch.eval_masks is not None:
                    valid = valid & batch.eval_masks[b].to(device=device, dtype=torch.bool).view(-1)
                valid_pt_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
                gt_v = gt_full[valid_pt_idx]
                num_sites = int(gt_v.shape[0])
                site_idx = torch.arange(num_sites, device=device, dtype=torch.long)

            n_v = int(gt_v.shape[0])
            if n_v < 4 or num_sites == 0:
                continue

            uniq_ids, counts = torch.unique(gt_v, return_counts=True)
            keep = counts >= self.min_points
            uniq_ids = uniq_ids[keep]
            counts = counts[keep]
            if uniq_ids.numel() == 0:
                continue

            if uniq_ids.numel() > k_slots:
                top_order = torch.argsort(counts, descending=True)[:k_slots]
                uniq_ids = uniq_ids[top_order]

            uniq_ids, _ = torch.sort(uniq_ids)
            g_cnt = int(uniq_ids.numel())
            pos = torch.searchsorted(uniq_ids, gt_v).clamp(max=g_cnt - 1)
            in_gt = uniq_ids[pos] == gt_v
            if not bool(in_gt.any().item()):
                continue

            gt_local_ingt = pos[in_gt]
            site_ingt = site_idx[in_gt]
            one_hot_g = F.one_hot(gt_local_ingt, num_classes=g_cnt).to(torch.float32)
            gt_vox_counts = torch.zeros((num_sites, g_cnt), dtype=torch.float32, device=device)
            gt_vox_counts.index_add_(0, site_ingt, one_hot_g)

            g_cnts = gt_vox_counts.sum(dim=0).clamp_min(1.0)
            vox_ingt_cnt = gt_vox_counts.sum(dim=1)
            vox_total_cnt = torch.bincount(site_idx, minlength=num_sites).to(torch.float32)

            stats.append(
                _SampleGTStats(
                    sample_idx=b,
                    g_cnt=g_cnt,
                    g_cnts=g_cnts,
                    gt_vox_counts=gt_vox_counts,
                    vox_total_cnt=vox_total_cnt,
                    vox_ingt_cnt=vox_ingt_cnt,
                )
            )
        return stats

    def _loss_for_head(
        self,
        logits_per_sample: list[Tensor],
        stats_list: list[_SampleGTStats],
        *,
        um_w_eff: float,
    ) -> Tensor:
        device = logits_per_sample[0].device
        bsz = len(logits_per_sample)
        sample_losses: list[Tensor] = [
            logits_per_sample[b].float().sum() * 0.0 for b in range(bsz)
        ]
        if not stats_list:
            return torch.stack(sample_losses).mean()

        log_probs_list: list[Tensor] = []
        probs_list: list[Tensor] = []
        cost_tensors: list[Tensor] = []

        for st in stats_list:
            lg = logits_per_sample[st.sample_idx].float()  # [K, V]
            log_p = F.log_softmax(lg, dim=0)
            p = log_p.exp()
            log_probs_list.append(log_p)
            probs_list.append(p)

            with torch.no_grad():
                p_det = p.detach()
                inter = st.gt_vox_counts.t() @ p_det.t()  # [G_b, K]
                pred_mass_all = p_det @ st.vox_total_cnt  # [K]
                denom = st.g_cnts.unsqueeze(1) + pred_mass_all.unsqueeze(0)
                dice = (2.0 * inter) / denom.clamp_min(1.0)
                cost_tensors.append(-dice)

        # Single batched GPU -> CPU transfer for all 24 Hungarian assignments in this head.
        all_costs_np = torch.cat(cost_tensors, dim=0).cpu().numpy()
        matched_cols_flat: list[int] = []
        row_offset = 0
        for st in stats_list:
            sub_cost = all_costs_np[row_offset : row_offset + st.g_cnt]
            row_offset += st.g_cnt
            r_ind, c_ind = linear_sum_assignment(sub_cost)
            cols = [0] * st.g_cnt
            for r, c in zip(r_ind, c_ind, strict=True):
                cols[int(r)] = int(c)
            matched_cols_flat.extend(cols)

        all_cols_gpu = torch.tensor(matched_cols_flat, dtype=torch.long, device=device)
        col_offset = 0

        for idx_s, st in enumerate(stats_list):
            b = st.sample_idx
            k_slots = int(log_probs_list[idx_s].shape[0])
            col_for_g = all_cols_gpu[col_offset : col_offset + st.g_cnt]
            col_offset += st.g_cnt

            log_p = log_probs_list[idx_s]  # [K, V]
            p = probs_list[idx_s]          # [K, V]

            matched_log_p = log_p.index_select(0, col_for_g)  # [G_b, V]
            ce_sum_g = -(st.gt_vox_counts.t() * matched_log_p).sum(dim=1)  # [G_b]
            loss_b = (ce_sum_g / st.g_cnts).mean()

            if self.point_ce_weight > 0.0:
                loss_b = loss_b + self.point_ce_weight * (ce_sum_g.sum() / st.g_cnts.sum())

            if self.dice_weight > 0.0 or (um_w_eff > 0.0 and st.g_cnt < k_slots):
                pred_mass_ingt = p @ st.vox_ingt_cnt  # [K]
                if self.dice_weight > 0.0:
                    matched_p = p.index_select(0, col_for_g)  # [G_b, V]
                    inter_grad = (st.gt_vox_counts.t() * matched_p).sum(dim=1)
                    pred_mass_g = pred_mass_ingt.index_select(0, col_for_g)
                    dice_g = (2.0 * inter_grad + 1.0) / (pred_mass_g + st.g_cnts + 1.0)
                    loss_b = loss_b + self.dice_weight * (1.0 - dice_g).mean()

                if um_w_eff > 0.0 and st.g_cnt < k_slots:
                    matched_mask = torch.zeros((k_slots,), dtype=torch.bool, device=device)
                    matched_mask[col_for_g] = True
                    unmatched_mass = pred_mass_ingt[~matched_mask]
                    loss_b = loss_b + um_w_eff * torch.log1p(unmatched_mass).mean()

            sample_losses[b] = loss_b

        return torch.stack(sample_losses).mean()

    def forward(
        self,
        pred: SegPrediction,
        batch: PointBatch,
        *,
        step: int = 0,
        include_aux: bool = True,
    ) -> tuple[Tensor, float]:
        if batch.instance_labels is None or not pred.mask_logits:
            device = pred.mask_logits[0].device if pred.mask_logits else torch.device("cpu")
            return torch.tensor(0.0, device=device), 0.0

        device = pred.mask_logits[0].device
        use_voxels = pred.voxel_logits is not None and len(pred.voxel_logits) == batch.batch_size
        main_logits: list[Tensor]
        if use_voxels:
            assert pred.voxel_logits is not None
            main_logits = pred.voxel_logits
        else:
            # Slice full-point logits to valid evaluated sites per sample
            main_logits = []
            for b in range(batch.batch_size):
                valid = pred.valid_masks[b].bool()
                if batch.eval_masks is not None:
                    valid = valid & batch.eval_masks[b].to(device=device, dtype=torch.bool).view(-1)
                main_logits.append(pred.mask_logits[b][:, valid])

        k_slots = int(pred.mask_logits[0].shape[0])
        um_w_eff = self.effective_unmatched_weight(step) if include_aux else 0.0

        with torch.amp.autocast(device_type=device.type, enabled=False):
            stats_list = self._precompute_voxel_gt_stats(
                pred, batch, k_slots=k_slots, use_voxels=use_voxels
            )
            mean_g = (
                float(np.mean([st.g_cnt for st in stats_list])) if stats_list else 0.0
            )
            loss = self._loss_for_head(main_logits, stats_list, um_w_eff=um_w_eff)

            if (
                include_aux
                and self.aux_weight > 0.0
                and use_voxels
                and pred.aux_voxel_logits
            ):
                n_aux = len(pred.aux_voxel_logits)
                sel_idx = sorted({n_aux // 2, n_aux - 1})
                aux_losses = [
                    self._loss_for_head(pred.aux_voxel_logits[idx_a], stats_list, um_w_eff=um_w_eff)
                    for idx_a in sel_idx
                ]
                loss = loss + self.aux_weight * torch.stack(aux_losses).mean()

            return loss, mean_g
