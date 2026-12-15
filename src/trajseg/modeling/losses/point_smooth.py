"""Spatial point smoothness loss (shared single-pass KNN + Ball Query in pure PyTorch)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from trajseg.math import gather_neighbors, knn_search, radius_knn_batch, validate_knn_backend
from trajseg.math.superpoints import estimate_local_geometry


class _FusedL1NeighborAutograd(torch.autograd.Function):
    """Memory-lean O(M*K) exact autograd for weighted L1 neighbor consistency across a whole batch.

    Eliminates materializing `[B, K_slots, N, K_nbr]` (`~20+ GiB` FP32 activation tensors) by
    accumulating coalesced `[M, K_slots]` row differences over the `K_nbr` neighbor columns.
    """

    @staticmethod
    def forward(ctx: Any, all_masks: Tensor, nbr_idx: Tensor, edge_w: Tensor) -> Tensor:
        total = all_masks.new_zeros(())
        for j in range(nbr_idx.shape[1]):
            idx_j = nbr_idx[:, j]
            diff_l1 = (all_masks - all_masks.index_select(0, idx_j)).abs().sum(dim=-1)
            total = total + (diff_l1 * edge_w[:, j]).sum()
        ctx.save_for_backward(all_masks, nbr_idx, edge_w)
        return total

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor, None, None]:
        all_masks, nbr_idx, edge_w = ctx.saved_tensors
        grad_m = torch.zeros_like(all_masks)
        for j in range(nbr_idx.shape[1]):
            idx_j = nbr_idx[:, j]
            wj = (edge_w[:, j] * grad_out).unsqueeze(-1)
            s = torch.sign(all_masks - all_masks.index_select(0, idx_j)).mul_(wj)
            grad_m.add_(s)
            grad_m.index_add_(0, idx_j, s.neg_())
        return grad_m, None, None


class _FusedDotNeighborAutograd(torch.autograd.Function):
    """Memory-lean O(M*K) exact autograd for weighted dot-product repulsion `sum(w_ij * (M_i · M_j))`."""

    @staticmethod
    def forward(ctx: Any, all_masks: Tensor, nbr_idx: Tensor, edge_w: Tensor) -> Tensor:
        total = all_masks.new_zeros(())
        for j in range(nbr_idx.shape[1]):
            idx_j = nbr_idx[:, j]
            dot = (all_masks * all_masks.index_select(0, idx_j)).sum(dim=-1)
            total = total + (dot * edge_w[:, j]).sum()
        ctx.save_for_backward(all_masks, nbr_idx, edge_w)
        return total

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor, None, None]:
        all_masks, nbr_idx, edge_w = ctx.saved_tensors
        grad_m = torch.zeros_like(all_masks)
        for j in range(nbr_idx.shape[1]):
            idx_j = nbr_idx[:, j]
            wj = (edge_w[:, j] * grad_out).unsqueeze(-1)
            grad_m.add_(all_masks.index_select(0, idx_j).mul(wj))
            grad_m.index_add_(0, idx_j, all_masks.mul(wj))
        return grad_m, None, None


def _neighbor_consistency_loss(
    mask: Tensor,
    dists: Tensor,
    idx: Tensor,
    *,
    k: int,
    radius: float,
    cross_entropy: bool,
    loss_norm: int,
) -> Tensor:
    """Compute mask smoothness given precomputed neighbor distances `[B, N, K_max]` and indices."""
    n_pts = mask.shape[1]
    if n_pts == 0:
        return mask.sum() * 0.0

    k_eff = min(k, idx.shape[-1])
    d_sub = dists[:, :, :k_eff]
    i_sub = idx[:, :, :k_eff]
    self_idx = i_sub[:, :, 0:1].expand_as(i_sub)
    filtered_idx = torch.where(d_sub > radius, self_idx, i_sub).clamp(min=0, max=n_pts - 1)

    nn_mask = gather_neighbors(mask, filtered_idx.detach())  # [B, K_cls, N, k_eff]
    ref = mask.permute(0, 2, 1).unsqueeze(3)  # [B, K_cls, N, 1]

    if cross_entropy:
        target = ref.expand_as(nn_mask).detach().clamp(1e-6, 1.0 - 1e-6)
        loss = (
            F.binary_cross_entropy(nn_mask.clamp(1e-6, 1.0 - 1e-6), target, reduction="none")
            .sum(dim=1)
            .mean(dim=-1)
        )
    else:
        loss = torch.linalg.vector_norm(ref - nn_mask, ord=loss_norm, dim=1).mean(dim=-1)
    return loss.mean()


class KnnLoss(nn.Module):
    """Standalone KNN smoothness term (delegates to shared neighbor consistency helper)."""

    def __init__(
        self,
        k: int = 8,
        radius: float = 0.3,
        cross_entropy: bool = False,
        loss_norm: int = 1,
    ) -> None:
        super().__init__()
        self.k = int(k)
        self.radius = float(radius)
        self.cross_entropy = bool(cross_entropy)
        self.loss_norm = int(loss_norm)

    def forward(
        self,
        pc: Tensor,
        mask: Tensor,
        *,
        precomputed: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        if pc.shape[1] == 0:
            return mask.sum() * 0.0
        dists, idx = precomputed if precomputed is not None else knn_search(pc, k=self.k)
        return _neighbor_consistency_loss(
            mask,
            dists,
            idx,
            k=self.k,
            radius=self.radius,
            cross_entropy=self.cross_entropy,
            loss_norm=self.loss_norm,
        )


class BallQLoss(nn.Module):
    """Standalone metric ball smoothness term (reuses precomputed KNN when provided)."""

    def __init__(
        self,
        k: int = 16,
        radius: float = 0.6,
        cross_entropy: bool = False,
        loss_norm: int = 1,
    ) -> None:
        super().__init__()
        self.k = int(k)
        self.radius = float(radius)
        self.cross_entropy = bool(cross_entropy)
        self.loss_norm = int(loss_norm)

    def forward(
        self,
        pc: Tensor,
        mask: Tensor,
        *,
        precomputed: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        if pc.shape[1] == 0:
            return mask.sum() * 0.0
        dists, idx = precomputed if precomputed is not None else knn_search(pc, k=self.k)
        return _neighbor_consistency_loss(
            mask,
            dists,
            idx,
            k=self.k,
            radius=self.radius,
            cross_entropy=self.cross_entropy,
            loss_norm=self.loss_norm,
        )


class PointSmoothLoss(nn.Module):
    """Combined KNN + Ball Query smoothness using a single shared KNN search per sample."""

    def __init__(
        self,
        w_knn: float = 3.0,
        w_ball_q: float = 1.0,
        knn_backend: str = "spatial_hash",
        max_points: int | None = None,
        knn_loss_params: dict[str, Any] | None = None,
        ball_q_loss_params: dict[str, Any] | None = None,
        surface_aware: bool = False,
        surface_normal_cos: float = 0.82,
        surface_planarity_thresh: float = 0.25,
        surface_sparse_radius: float = 0.45,
        surface_concavity_thresh: float = 0.12,
        surface_repulsion_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.w_knn = float(w_knn)
        self.w_ball_q = float(w_ball_q)
        self.knn_backend = str(knn_backend)
        validate_knn_backend(self.knn_backend)
        self.max_points = int(max_points) if max_points is not None else None
        self.knn_loss = KnnLoss(**(dict(knn_loss_params) if knn_loss_params else {}))
        self.ball_q_loss = BallQLoss(**(dict(ball_q_loss_params) if ball_q_loss_params else {}))
        self.surface_aware = bool(surface_aware)
        self.surface_normal_cos = float(surface_normal_cos)
        self.surface_planarity_thresh = float(surface_planarity_thresh)
        self.surface_sparse_radius = float(surface_sparse_radius)
        self.surface_concavity_thresh = float(surface_concavity_thresh)
        self.surface_repulsion_weight = float(surface_repulsion_weight)

    def forward(self, pcs: Sequence[Tensor], masks: Sequence[Tensor]) -> Tensor:
        if not pcs:
            return torch.tensor(0.0)

        device = masks[0].device
        k_max = max(self.knn_loss.k, self.ball_q_loss.k)
        r_max = max(self.knn_loss.radius, self.ball_q_loss.radius)

        can_fuse_l1 = (
            not self.knn_loss.cross_entropy
            and not self.ball_q_loss.cross_entropy
            and self.knn_loss.loss_norm == 1
            and self.ball_q_loss.loss_norm == 1
        )

        # Run neighbor mask differences & 25k-voxel reductions in FP32 to avoid BF16 summation loss.
        with torch.amp.autocast(device_type=device.type, enabled=False):
            valid_pcs: list[Tensor] = []
            valid_masks: list[Tensor] = []
            for pc, mask in zip(pcs, masks, strict=True):
                n_pts = int(pc.shape[0])
                if n_pts == 0:
                    continue
                pc_dev = pc.to(device=device, dtype=torch.float32)
                mask_dev = mask.to(device=device, dtype=torch.float32)
                if self.max_points is not None and n_pts > self.max_points:
                    perm = torch.randperm(n_pts, device=device)[: self.max_points]
                    pc_dev = pc_dev[perm]
                    mask_dev = mask_dev[:, perm]
                valid_pcs.append(pc_dev)
                valid_masks.append(mask_dev)

            if not valid_pcs:
                return torch.tensor(0.0, device=device, dtype=torch.float32)

            if can_fuse_l1:
                return self._forward_fused_l1(valid_pcs, valid_masks, k_max=k_max, r_max=r_max)

            losses: list[Tensor] = []
            if self.knn_backend == "spatial_hash":
                d_cat, i_cat = radius_knn_batch(valid_pcs, k=k_max, max_radius=r_max)
                offset = 0
                for pc_dev, mask_dev in zip(valid_pcs, valid_masks, strict=True):
                    n_b = int(pc_dev.shape[0])
                    k_b = min(k_max, n_b)
                    d_b = d_cat[offset : offset + n_b, :k_b].unsqueeze(0)
                    i_b = (i_cat[offset : offset + n_b, :k_b] - offset).clamp(0, n_b - 1).unsqueeze(0)
                    offset += n_b
                    pc_b = pc_dev.unsqueeze(0)
                    mask_b = mask_dev.permute(1, 0).unsqueeze(0)
                    precomputed = (d_b, i_b)
                    losses.append(
                        self.w_knn * self.knn_loss(pc_b, mask_b, precomputed=precomputed)
                        + self.w_ball_q * self.ball_q_loss(pc_b, mask_b, precomputed=precomputed)
                    )
            else:
                for pc_dev, mask_dev in zip(valid_pcs, valid_masks, strict=True):
                    pc_b = pc_dev.unsqueeze(0)
                    mask_b = mask_dev.permute(1, 0).unsqueeze(0)
                    precomputed = knn_search(pc_b, k=k_max, backend=self.knn_backend)
                    losses.append(
                        self.w_knn * self.knn_loss(pc_b, mask_b, precomputed=precomputed)
                        + self.w_ball_q * self.ball_q_loss(pc_b, mask_b, precomputed=precomputed)
                    )
            return torch.stack(losses).mean()

    def _forward_fused_l1(
        self,
        valid_pcs: list[Tensor],
        valid_masks: list[Tensor],
        *,
        k_max: int,
        r_max: float,
    ) -> Tensor:
        device = valid_masks[0].device
        b_valid = len(valid_pcs)
        sizes = [int(p.shape[0]) for p in valid_pcs]
        m_total = sum(sizes)

        with torch.no_grad():
            if self.knn_backend == "spatial_hash":
                dists, nbr_idx = radius_knn_batch(valid_pcs, k=k_max, max_radius=r_max)
            else:
                d_parts: list[Tensor] = []
                i_parts: list[Tensor] = []
                k_eff_global = min(k_max, max(m_total, 1))
                offset = 0
                for pc_dev in valid_pcs:
                    n_b = int(pc_dev.shape[0])
                    d_b, i_b = knn_search(pc_dev.unsqueeze(0), k=k_eff_global, backend=self.knn_backend)
                    k_b = d_b.shape[-1]
                    if k_b < k_eff_global:
                        pad_d = torch.full(
                            (n_b, k_eff_global - k_b), float("inf"), dtype=torch.float32, device=device
                        )
                        pad_i = (
                            torch.arange(offset, offset + n_b, dtype=torch.long, device=device)
                            .unsqueeze(1)
                            .expand(n_b, k_eff_global - k_b)
                        )
                        d_parts.append(torch.cat([d_b[0], pad_d], dim=1))
                        i_parts.append(torch.cat([i_b[0] + offset, pad_i], dim=1))
                    else:
                        d_parts.append(d_b[0])
                        i_parts.append(i_b[0] + offset)
                    offset += n_b
                dists = torch.cat(d_parts, dim=0)
                nbr_idx = torch.cat(i_parts, dim=0)

            k_cols = int(dists.shape[1])
            sizes_t = torch.tensor(sizes, dtype=torch.long, device=device)
            n_per_pt = torch.repeat_interleave(sizes_t, sizes_t).unsqueeze(1)  # [M, 1]
            k1_per_pt = n_per_pt.clamp(max=self.knn_loss.k)
            k2_per_pt = n_per_pt.clamp(max=self.ball_q_loss.k)
            inv_bn = 1.0 / (float(b_valid) * n_per_pt.to(torch.float32))
            col_idx = torch.arange(k_cols, dtype=torch.long, device=device).unsqueeze(0)

            w1 = torch.where(
                (col_idx < k1_per_pt) & (dists <= self.knn_loss.radius),
                (self.w_knn / k1_per_pt.to(torch.float32)) * inv_bn,
                0.0,
            )
            w2 = torch.where(
                (col_idx < k2_per_pt) & (dists <= self.ball_q_loss.radius),
                (self.w_ball_q / k2_per_pt.to(torch.float32)) * inv_bn,
                0.0,
            )
            edge_w = w1 + w2
            self_ids = torch.arange(m_total, dtype=torch.long, device=device).unsqueeze(1)
            edge_w = torch.where(nbr_idx == self_ids, 0.0, edge_w)

            rep_w: Tensor | None = None
            if self.surface_aware:
                normals, planarity, _, valid_counts = estimate_local_geometry(
                    valid_pcs, k_pca=16, r_pca=0.85
                )
                safe_nbr = nbr_idx.clamp(0, m_total - 1)
                n_i = normals.unsqueeze(1)
                n_j = normals[safe_nbr]
                cos_n = (n_i * n_j).sum(dim=-1)

                both_dense = (valid_counts.unsqueeze(1) >= 6) & (valid_counts[safe_nbr] >= 6)
                both_planar = (planarity.unsqueeze(1) >= self.surface_planarity_thresh) & (
                    planarity[safe_nbr] >= self.surface_planarity_thresh
                )
                all_pts = torch.cat(valid_pcs, dim=0)
                d_ij = (all_pts[safe_nbr] - all_pts.unsqueeze(1)) / dists.clamp_min(1e-5).unsqueeze(-1)
                convexity = ((n_j - n_i) * d_ij).sum(dim=-1)

                # 3-way geometric edge partition:
                # 1) Smooth intra-surface -> L1 attract
                # 2) Concave inter-object crease (cos_n < thresh & concave) -> optional M_i · M_j repel
                # 3) Convex corner (e.g. car roof <-> door) -> neutral (0 weight; FlowSmooth decides merge)
                same_surface = (
                    both_dense
                    & both_planar
                    & (cos_n >= self.surface_normal_cos)
                    & (convexity >= -self.surface_concavity_thresh)
                ) | ((~both_dense) & (dists <= self.surface_sparse_radius))
                edge_w = torch.where(same_surface, edge_w, 0.0)

                if self.surface_repulsion_weight > 0.0:
                    is_concave = (
                        both_dense
                        & both_planar
                        & (nbr_idx != self_ids)
                        & (col_idx < k2_per_pt)
                        & (dists <= self.ball_q_loss.radius)
                        & (cos_n < self.surface_normal_cos)
                        & (convexity < -self.surface_concavity_thresh)
                    )
                    rep_w = torch.where(
                        is_concave,
                        (self.surface_repulsion_weight / k2_per_pt.to(torch.float32)) * inv_bn,
                        0.0,
                    )

        all_masks = torch.cat(
            [m.transpose(0, 1).contiguous() for m in valid_masks], dim=0
        )  # [M, K_slots]
        loss = _FusedL1NeighborAutograd.apply(all_masks, nbr_idx, edge_w)
        if rep_w is not None:
            loss = loss + _FusedDotNeighborAutograd.apply(all_masks, nbr_idx, rep_w)
        return loss
