"""Low-rank 3D trajectory loss for multi-frame motion segmentation."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class BinaryMaskSTE(torch.autograd.Function):
    """Hard one-hot argmax in forward pass with Straight-Through Estimator in backward."""

    @staticmethod
    def forward(ctx, mask: Tensor) -> Tensor:  # noqa: ARG004
        argmax_index = torch.argmax(mask, dim=0)
        one_hot = F.one_hot(argmax_index, num_classes=mask.shape[0])
        return one_hot.float().permute(1, 0)

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> Tensor:  # noqa: ARG004
        return grad_output


class TrajectoryLoss3D(nn.Module):
    """Low-rank SVD trajectory loss encouraging rigid multi-frame trajectories per segment."""

    def __init__(
        self,
        r: int = 4,
        criterion: str = "L2",
        downsample_ratio: int = 4,
    ) -> None:
        super().__init__()
        self.r = int(r)
        self.downsample_ratio = max(1, int(downsample_ratio))
        self.criterion = (
            nn.MSELoss(reduction="sum")
            if criterion.upper() == "L2"
            else nn.L1Loss(reduction="sum")
        )

    def forward(
        self,
        trajectories_list: list[Tensor | np.ndarray],
        masks_list: list[Tensor],
        train: bool = True,
    ) -> Tensor:
        if not train or not masks_list:
            device = masks_list[0].device if masks_list else torch.device("cpu")
            return torch.tensor(0.0, device=device)

        device = masks_list[0].device
        total_loss = torch.tensor(0.0, device=device)
        valid_batches = 0

        for traj, mask_all in zip(trajectories_list, masks_list, strict=True):
            if isinstance(traj, np.ndarray):
                traj = torch.from_numpy(traj).float()
            traj = traj.to(device)
            mask_all = mask_all.to(device)

            # Expected [T, N, 3]; also support [N, T, 3]
            if traj.ndim != 3:
                continue
            if traj.shape[0] == mask_all.shape[1] and traj.shape[1] != mask_all.shape[1]:
                traj = traj.permute(1, 0, 2)

            mask_sub = mask_all[:, :: self.downsample_ratio]
            traj_sub = traj[:, :: self.downsample_ratio, :]
            if traj_sub.shape[1] == 0:
                continue

            traj_matrix = traj_sub.permute(2, 0, 1).reshape(-1, traj_sub.shape[1])  # [3*T, N_sub]
            mask_binary = BinaryMaskSTE.apply(mask_sub)  # [K, N_sub]

            sample_loss = torch.tensor(0.0, device=device)
            for k in range(mask_binary.shape[0]):
                mk = mask_binary[k]
                if mk.sum() == 0:
                    continue
                pk = traj_matrix * mk.unsqueeze(0)
                try:
                    _, singular_vals, _ = torch.linalg.svd(pk, full_matrices=False)
                    if singular_vals.shape[0] > self.r:
                        sample_loss = sample_loss + singular_vals[self.r :].mean()
                except RuntimeError:
                    continue

            total_loss = total_loss + sample_loss
            valid_batches += 1

        return total_loss / max(valid_batches, 1)
