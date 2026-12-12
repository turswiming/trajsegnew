"""Pure-PyTorch 3D spatial operators (dynamic voxelization, scatter, KNN, ball query).

Replaces external uncompiled `assets.cuda.mmcv` (`Voxelization`, `DynamicScatter`)
and provides automatic fallback when `pytorch3d.ops` is not installed.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch
from torch import Tensor

try:
    from pytorch3d.ops import ball_query as _p3d_ball_query
    from pytorch3d.ops import knn_gather as _p3d_knn_gather
    from pytorch3d.ops import knn_points as _p3d_knn_points

    HAS_PYTORCH3D = True
except ImportError:
    HAS_PYTORCH3D = False


def dynamic_voxelize(
    points: Tensor,
    voxel_size: Sequence[float],
    point_cloud_range: Sequence[float],
) -> tuple[Tensor, Tensor, Tensor]:
    """Assign 3D points to integer voxel grid coordinates [z_idx, y_idx, x_idx].

    Points containing NaNs or falling outside `[min_bound, max_bound)` are filtered out.

    Args:
        points: Point tensor of shape `[N, C]` (`C >= 3`, first 3 cols are `x, y, z`).
        voxel_size: `[vx, vy, vz]`.
        point_cloud_range: `[x_min, y_min, z_min, x_max, y_max, z_max]`.

    Returns:
        valid_points: `[M, C]` filtered points inside the grid.
        voxel_coords_zyx: `[M, 3]` int32 coordinates in `(z, y, x)` order.
        valid_indices: `[M]` int64 indices mapping back to input `points`.
    """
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
    """Aggregate per-point features into unique voxels using native PyTorch scatter ops.

    Args:
        point_feats: `[M, C]` per-point feature tensor.
        voxel_coords_zyx: `[M, 3]` integer voxel coordinates `(z, y, x)`.
        reduce: `"mean"` or `"max"`.

    Returns:
        voxel_feats: `[V, C]` aggregated voxel features.
        unique_coors_zyx: `[V, 3]` unique voxel coordinates `(z, y, x)`.
        point_to_voxel: `[M]` int64 inverse mapping from each point to its unique voxel `[0, V)`.
    """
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


def knn_search(
    pc: Tensor,
    k: int,
    chunk_size: int = 2048,
) -> tuple[Tensor, Tensor]:
    """Find K nearest neighbors within each point cloud `[B, N, 3]`.

    Uses `pytorch3d.ops.knn_points` when available, otherwise chunked `torch.cdist`.

    Returns:
        euclid_dists: `[B, N, k_eff]` Euclidean distances.
        idx: `[B, N, k_eff]` int64 neighbor indices.
    """
    bsz, n_pts, _ = pc.shape
    k_eff = min(k, max(n_pts, 1))
    if n_pts == 0:
        return (
            pc.new_empty((bsz, 0, 0)),
            torch.empty((bsz, 0, 0), dtype=torch.long, device=pc.device),
        )

    if HAS_PYTORCH3D and pc.is_cuda:
        sq_dists, idx, _ = _p3d_knn_points(pc, pc, K=k_eff, return_nn=False)
        return sq_dists.clamp_min(0.0).sqrt(), idx.to(torch.long)

    dists_list: list[Tensor] = []
    idx_list: list[Tensor] = []
    with torch.no_grad():
        for start in range(0, n_pts, chunk_size):
            end = min(start + chunk_size, n_pts)
            d_chunk = torch.cdist(pc[:, start:end], pc, p=2.0)  # [B, chunk, N]
            top_d, top_i = torch.topk(d_chunk, k=k_eff, dim=-1, largest=False, sorted=True)
            dists_list.append(top_d)
            idx_list.append(top_i)
    return torch.cat(dists_list, dim=1), torch.cat(idx_list, dim=1)


def ball_query_search(
    pc: Tensor,
    k: int,
    radius: float,
    chunk_size: int = 2048,
) -> Tensor:
    """Find up to `k` neighbors within `radius` for each point in `[B, N, 3]`.

    Slots with no neighbor inside `radius` are filled with the query point's own index.
    """
    bsz, n_pts, _ = pc.shape
    if n_pts == 0:
        return torch.empty((bsz, 0, 0), dtype=torch.long, device=pc.device)

    k_eff = min(k, n_pts)
    self_idx = torch.arange(n_pts, device=pc.device, dtype=torch.long).view(1, n_pts, 1).expand(bsz, n_pts, k_eff)

    if HAS_PYTORCH3D and pc.is_cuda:
        res = _p3d_ball_query(pc, pc, K=k_eff, radius=radius)
        idx = res.idx if hasattr(res, "idx") else res
        idx = idx.to(torch.long)
        return torch.where(idx < 0, self_idx, idx)

    dists, idx = knn_search(pc, k=k_eff, chunk_size=chunk_size)
    return torch.where(dists <= radius, idx, self_idx)


def gather_neighbors(feats: Tensor, idx: Tensor) -> Tensor:
    """Gather neighbor features `[B, N, C]` at indices `[B, N, K]` -> `[B, C, N, K]`."""
    if HAS_PYTORCH3D and feats.is_cuda:
        return _p3d_knn_gather(feats, idx).permute(0, 3, 1, 2).contiguous()

    bsz, n_pts, k_neighbors = idx.shape
    c_dim = feats.shape[2]
    flat_idx = idx.reshape(bsz, n_pts * k_neighbors).unsqueeze(-1).expand(-1, -1, c_dim)
    gathered = torch.gather(feats, dim=1, index=flat_idx).view(bsz, n_pts, k_neighbors, c_dim)
    return gathered.permute(0, 3, 1, 2).contiguous()
