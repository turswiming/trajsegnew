"""Pure-PyTorch 3D dynamic voxelization and scatter primitives."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch
from torch import Tensor


def dynamic_voxelize(
    points: Tensor,
    voxel_size: Sequence[float],
    point_cloud_range: Sequence[float],
) -> tuple[Tensor, Tensor, Tensor]:
    """Assign 3D points `[N, C]` to integer voxel coordinates `(z, y, x)` inside `point_cloud_range`."""
    device = points.device
    dtype = points.dtype
    n_pts = points.shape[0]
    if n_pts == 0:
        return (
            points,
            torch.empty((0, 3), dtype=torch.int32, device=device),
            torch.empty((0,), dtype=torch.long, device=device),
        )

    pc_range = torch.tensor(point_cloud_range, dtype=dtype, device=device)
    v_size = torch.tensor(voxel_size, dtype=dtype, device=device)
    min_bound = pc_range[:3]
    max_bound = pc_range[3:]
    grid_size = torch.ceil((max_bound - min_bound) / v_size).to(torch.int32)

    orig_indices = torch.arange(n_pts, dtype=torch.long, device=device)
    finite_mask = torch.isfinite(points[:, :3]).all(dim=1)
    pts = points[finite_mask]
    orig_indices = orig_indices[finite_mask]

    coords_xyz = torch.floor((pts[:, :3] - min_bound) / v_size).to(torch.int32)
    in_bounds = (
        (pts[:, 0] >= min_bound[0])
        & (pts[:, 0] < max_bound[0])
        & (pts[:, 1] >= min_bound[1])
        & (pts[:, 1] < max_bound[1])
        & (pts[:, 2] >= min_bound[2])
        & (pts[:, 2] < max_bound[2])
        & (coords_xyz[:, 0] >= 0)
        & (coords_xyz[:, 0] < grid_size[0])
        & (coords_xyz[:, 1] >= 0)
        & (coords_xyz[:, 1] < grid_size[1])
        & (coords_xyz[:, 2] >= 0)
        & (coords_xyz[:, 2] < grid_size[2])
    )

    valid_points = pts[in_bounds]
    coords_xyz = coords_xyz[in_bounds]
    valid_indices = orig_indices[in_bounds]
    voxel_coords_zyx = coords_xyz[:, [2, 1, 0]].contiguous()
    return valid_points, voxel_coords_zyx, valid_indices


def dynamic_scatter(
    point_feats: Tensor,
    voxel_coords_zyx: Tensor,
    reduce: Literal["mean", "max"] = "mean",
) -> tuple[Tensor, Tensor, Tensor]:
    """Aggregate per-point features `[M, C]` into unique voxels `[V, C]` with inverse map `[M]`."""
    if point_feats.shape[0] == 0:
        return (
            point_feats.new_empty((0, point_feats.shape[1])),
            voxel_coords_zyx.new_empty((0, 3)),
            torch.empty((0,), dtype=torch.long, device=point_feats.device),
        )

    unique_coors, inverse_idx, counts = torch.unique(
        voxel_coords_zyx, dim=0, return_inverse=True, return_counts=True
    )
    num_voxels = unique_coors.shape[0]
    feat_dim = point_feats.shape[1]

    if reduce == "mean":
        voxel_feats = point_feats.new_zeros((num_voxels, feat_dim))
        voxel_feats.index_add_(0, inverse_idx, point_feats)
        voxel_feats = voxel_feats / counts.clamp_min(1).unsqueeze(1).to(point_feats.dtype)
    elif reduce == "max":
        voxel_feats = point_feats.new_full((num_voxels, feat_dim), float("-inf"))
        idx_expanded = inverse_idx.unsqueeze(1).expand(-1, feat_dim)
        voxel_feats.scatter_reduce_(0, idx_expanded, point_feats, reduce="amax", include_self=False)
    else:
        raise ValueError(f"Unsupported reduction mode: {reduce}")

    return voxel_feats, unique_coors, inverse_idx
