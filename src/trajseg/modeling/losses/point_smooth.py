"""Spatial point smoothness loss (shared single-pass KNN + Ball Query in pure PyTorch)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from trajseg.math import gather_neighbors, knn_search, validate_knn_backend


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
        knn_backend: str = "chunked",
        max_points: int | None = None,
        knn_loss_params: dict[str, Any] | None = None,
        ball_q_loss_params: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.w_knn = float(w_knn)
        self.w_ball_q = float(w_ball_q)
        self.knn_backend = str(knn_backend)
        validate_knn_backend(self.knn_backend)
        self.max_points = int(max_points) if max_points is not None else None
        self.knn_loss = KnnLoss(**(dict(knn_loss_params) if knn_loss_params else {}))
        self.ball_q_loss = BallQLoss(**(dict(ball_q_loss_params) if ball_q_loss_params else {}))

    def forward(self, pcs: Sequence[Tensor], masks: Sequence[Tensor]) -> Tensor:
        if not pcs:
            return torch.tensor(0.0)

        device = masks[0].device
        k_max = max(self.knn_loss.k, self.ball_q_loss.k)
        losses: list[Tensor] = []

        # Run neighbor mask differences & 25k-voxel reductions in FP32 to avoid BF16 summation loss.
        with torch.amp.autocast(device_type=device.type, enabled=False):
            for pc, mask in zip(pcs, masks, strict=True):
                n_pts = pc.shape[0]
                if n_pts == 0:
                    continue

                pc_dev = pc.to(device=device, dtype=torch.float32)
                mask_dev = mask.to(device=device, dtype=torch.float32)
                if self.max_points is not None and n_pts > self.max_points:
                    perm = torch.randperm(n_pts, device=device)[: self.max_points]
                    pc_dev = pc_dev[perm]
                    mask_dev = mask_dev[:, perm]

                pc_b = pc_dev.unsqueeze(0)  # [1, M, 3]
                mask_b = mask_dev.permute(1, 0).unsqueeze(0)  # [1, M, K]
                # Single shared KNN pass serves both KnnLoss and BallQLoss (2x faster).
                precomputed = knn_search(pc_b, k=k_max, backend=self.knn_backend)

                sample_loss = (
                    self.w_knn * self.knn_loss(pc_b, mask_b, precomputed=precomputed)
                    + self.w_ball_q * self.ball_q_loss(pc_b, mask_b, precomputed=precomputed)
                )
                losses.append(sample_loss)

            if not losses:
                return torch.tensor(0.0, device=device, dtype=torch.float32)
            return torch.stack(losses).mean()
