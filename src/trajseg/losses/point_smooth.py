"""Spatial point smoothness loss (KNN + Ball Query) with native PyTorch fallback."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from trajseg.geometry.ops import ball_query_search, gather_neighbors, knn_search


class KnnLoss(nn.Module):
    """Encourages spatially adjacent KNN points within `radius` to share mask assignments."""

    def __init__(
        self,
        k: int = 8,
        radius: float = 0.3,
        cross_entropy: bool = False,
        loss_norm: int = 1,
    ) -> None:
        super().__init__()
        self.k = k
        self.radius = radius
        self.cross_entropy = cross_entropy
        self.loss_norm = loss_norm

    def forward(self, pc: Tensor, mask: Tensor) -> Tensor:
        """
        Args:
            pc: `[B, N, 3]` point coordinates.
            mask: `[B, N, K]` segmentation probabilities.
        """
        if pc.shape[1] == 0:
            return mask.sum() * 0.0

        euclid_dists, idx = knn_search(pc, k=self.k)
        self_idx = idx[:, :, 0:1].expand_as(idx)
        idx = torch.where(euclid_dists > self.radius, self_idx, idx)
        idx = idx.clamp(min=0, max=pc.shape[1] - 1)

        nn_mask = gather_neighbors(mask, idx.detach())  # [B, K_cls, N, k_eff]
        ref = mask.permute(0, 2, 1).unsqueeze(3)  # [B, K_cls, N, 1]

        if self.cross_entropy:
            target = ref.expand_as(nn_mask).detach().clamp(1e-6, 1.0 - 1e-6)
            loss = F.binary_cross_entropy(
                nn_mask.clamp(1e-6, 1.0 - 1e-6), target, reduction="none"
            ).sum(dim=1).mean(dim=-1)
        else:
            loss = torch.linalg.vector_norm(ref - nn_mask, ord=self.loss_norm, dim=1).mean(dim=-1)
        return loss.mean()


class BallQLoss(nn.Module):
    """Encourages points within a metric ball of `radius` to share mask assignments."""

    def __init__(
        self,
        k: int = 16,
        radius: float = 0.6,
        cross_entropy: bool = False,
        loss_norm: int = 1,
    ) -> None:
        super().__init__()
        self.k = k
        self.radius = radius
        self.cross_entropy = cross_entropy
        self.loss_norm = loss_norm

    def forward(self, pc: Tensor, mask: Tensor) -> Tensor:
        if pc.shape[1] == 0:
            return mask.sum() * 0.0

        idx = ball_query_search(pc, k=self.k, radius=self.radius)
        idx = idx.clamp(min=0, max=pc.shape[1] - 1)

        nn_mask = gather_neighbors(mask, idx.detach())  # [B, K_cls, N, k_eff]
        ref = mask.permute(0, 2, 1).unsqueeze(3)  # [B, K_cls, N, 1]

        if self.cross_entropy:
            target = ref.expand_as(nn_mask).detach().clamp(1e-6, 1.0 - 1e-6)
            loss = F.binary_cross_entropy(
                nn_mask.clamp(1e-6, 1.0 - 1e-6), target, reduction="none"
            ).sum(dim=1).mean(dim=-1)
        else:
            loss = torch.linalg.vector_norm(ref - nn_mask, ord=self.loss_norm, dim=1).mean(dim=-1)
        return loss.mean()


class PointSmoothLoss(nn.Module):
    """Combined KNN + Ball Query spatial smoothness loss over variable-length point clouds."""

    def __init__(
        self,
        w_knn: float = 3.0,
        w_ball_q: float = 1.0,
        knn_loss_params: dict[str, Any] | None = None,
        ball_q_loss_params: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.w_knn = float(w_knn)
        self.w_ball_q = float(w_ball_q)
        self.knn_loss = KnnLoss(**(dict(knn_loss_params) if knn_loss_params else {}))
        self.ball_q_loss = BallQLoss(**(dict(ball_q_loss_params) if ball_q_loss_params else {}))

    def forward(self, pcs: Sequence[Tensor], masks: Sequence[Tensor]) -> Tensor:
        if not pcs:
            return torch.tensor(0.0)

        device = masks[0].device
        losses: list[Tensor] = []
        for pc, mask in zip(pcs, masks, strict=True):
            if pc.shape[0] == 0:
                continue
            pc_b = pc.to(device).unsqueeze(0)  # [1, N, 3]
            mask_b = mask.to(device).permute(1, 0).unsqueeze(0)  # [1, N, K]
            sample_loss = (
                self.w_knn * self.knn_loss(pc_b, mask_b)
                + self.w_ball_q * self.ball_q_loss(pc_b, mask_b)
            )
            losses.append(sample_loss)

        if not losses:
            return torch.tensor(0.0, device=device)
        return torch.stack(losses).mean()
