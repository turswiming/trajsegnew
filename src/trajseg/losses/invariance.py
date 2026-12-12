"""Multi-view segmentation invariance loss with Hungarian IoU matching."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import Tensor


def match_mask_by_iou(mask1: Tensor, mask2: Tensor) -> Tensor:
    """Align slot ordering between two `[B, N, K]` mask tensors via Hungarian IoU matching."""
    batch_size, _, num_objects = mask1.size()
    seg1 = F.one_hot(mask1.argmax(-1).detach(), num_classes=num_objects).float()
    seg2 = F.one_hot(mask2.argmax(-1).detach(), num_classes=num_objects).float()

    intersection = torch.einsum("bng,bnp->bgp", seg1, seg2)
    union = seg1.sum(dim=1).unsqueeze(-1) + seg2.sum(dim=1, keepdim=True) - intersection
    iou = intersection / union.clamp_min(1e-10)

    perms = []
    for b in range(batch_size):
        _, col_ind = linear_sum_assignment(iou[b].cpu().numpy(), maximize=True)
        perms.append(col_ind)
    perm_idx = torch.from_numpy(np.stack(perms, axis=0)).to(mask1.device)
    return F.one_hot(perm_idx, num_classes=num_objects).float()


class InvarianceLoss(nn.Module):
    """Penalizes mask inconsistency across views after optimal slot permutation."""

    def __init__(self, cross_entropy: bool = False, loss_norm: int = 2) -> None:
        super().__init__()
        self.cross_entropy = cross_entropy
        self.loss_norm = loss_norm

    def _distance(self, pred: Tensor, target: Tensor) -> Tensor:
        if self.cross_entropy:
            return F.binary_cross_entropy(
                pred.clamp(1e-6, 1.0 - 1e-6),
                target.clamp(1e-6, 1.0 - 1e-6),
                reduction="none",
            ).sum(dim=1).mean()
        return torch.linalg.vector_norm(pred - target, ord=self.loss_norm, dim=-1).mean()

    def forward(self, mask1: Tensor, mask2: Tensor) -> Tensor:
        perm2 = match_mask_by_iou(mask1, mask2)
        target1 = torch.einsum("bij,bnj->bni", perm2, mask2).detach()
        perm1 = match_mask_by_iou(mask2, mask1)
        target2 = torch.einsum("bij,bnj->bni", perm1, mask1).detach()
        return self._distance(mask1, target1) + self._distance(mask2, target2)
