"""3D rigid-body + mild similarity data augmentation for outdoor LiDAR point clouds."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch.utils.data import Dataset


class RigidAugment3DDataset(Dataset):
    """Wraps a point-cloud Dataset with on-the-fly 3D flip, Z-rotation, scale, and translation jitter.

    Transforms `pc` (`[N, 3]`) by $p' = s R_z(\\theta) F_{xy} p + \\Delta t$ and `flow` (`[N, 3]`) /
    `multi_flows` (`[H, N, 3]`) consistently by $\\Delta p' = s R_z(\\theta) F_{xy} \\Delta p$, while
    preserving point-wise `instance_label`, `eval_mask`, and cached `input_mask` indices.
    """

    def __init__(
        self,
        base_dataset: Dataset,
        *,
        flip_xy: bool = False,
        flip_y: bool = True,
        rot_z_rad: float = math.pi / 6.0,
        scale_jitter: float = 0.05,
        trans_xy: float = 0.5,
        trans_z: float = 0.1,
    ) -> None:
        self.base_dataset = base_dataset
        self.flip_x = bool(flip_xy)
        self.flip_y = bool(flip_xy or flip_y)
        self.rot_z_rad = float(rot_z_rad)
        self.scale_jitter = float(scale_jitter)
        self.trans_xy = float(trans_xy)
        self.trans_z = float(trans_z)

    def __len__(self) -> int:
        return len(self.base_dataset)  # type: ignore[arg-type]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        raw = self.base_dataset[idx]
        sample = dict(raw)
        pc: torch.Tensor = sample["pc"].clone()
        flow: torch.Tensor | None = sample["flow"].clone() if "flow" in sample else None
        mflows: torch.Tensor | None = (
            sample["multi_flows"].clone()
            if "multi_flows" in sample and isinstance(sample["multi_flows"], torch.Tensor)
            else None
        )
        if pc.shape[0] == 0:
            return sample

        if self.flip_x and bool(torch.rand(()) < 0.5):
            pc[:, 0] = -pc[:, 0]
            if flow is not None:
                flow[:, 0] = -flow[:, 0]
            if mflows is not None:
                mflows[:, :, 0] = -mflows[:, :, 0]
        if self.flip_y and bool(torch.rand(()) < 0.5):
            pc[:, 1] = -pc[:, 1]
            if flow is not None:
                flow[:, 1] = -flow[:, 1]
            if mflows is not None:
                mflows[:, :, 1] = -mflows[:, :, 1]

        if self.rot_z_rad > 0.0:
            theta = float((torch.rand(()) * 2.0 - 1.0).item()) * self.rot_z_rad
            c = math.cos(theta)
            s = math.sin(theta)
            x0, y0 = pc[:, 0].clone(), pc[:, 1].clone()
            pc[:, 0] = c * x0 - s * y0
            pc[:, 1] = s * x0 + c * y0
            if flow is not None:
                fx0, fy0 = flow[:, 0].clone(), flow[:, 1].clone()
                flow[:, 0] = c * fx0 - s * fy0
                flow[:, 1] = s * fx0 + c * fy0
            if mflows is not None:
                mx0, my0 = mflows[:, :, 0].clone(), mflows[:, :, 1].clone()
                mflows[:, :, 0] = c * mx0 - s * my0
                mflows[:, :, 1] = s * mx0 + c * my0

        if self.scale_jitter > 0.0:
            scale = 1.0 + float((torch.rand(()) * 2.0 - 1.0).item()) * self.scale_jitter
            pc.mul_(scale)
            if flow is not None:
                flow.mul_(scale)
            if mflows is not None:
                mflows.mul_(scale)

        if self.trans_xy > 0.0:
            dx = float((torch.rand(()) * 2.0 - 1.0).item()) * self.trans_xy
            dy = float((torch.rand(()) * 2.0 - 1.0).item()) * self.trans_xy
            pc[:, 0].add_(dx)
            pc[:, 1].add_(dy)
        if self.trans_z > 0.0:
            dz = float((torch.rand(()) * 2.0 - 1.0).item()) * self.trans_z
            pc[:, 2].add_(dz)

        sample["pc"] = pc
        if flow is not None:
            sample["flow"] = flow
        if mflows is not None:
            sample["multi_flows"] = mflows
        return sample
