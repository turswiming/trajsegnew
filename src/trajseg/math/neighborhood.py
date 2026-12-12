"""Pure-PyTorch 3D spatial neighborhood primitives (KNN, ball query, gather)."""

from __future__ import annotations

import torch
from torch import Tensor

try:
    from pytorch3d.ops import ball_query as _p3d_ball_query
    from pytorch3d.ops import knn_gather as _p3d_knn_gather
    from pytorch3d.ops import knn_points as _p3d_knn_points

    HAS_PYTORCH3D = True
except ImportError:
    HAS_PYTORCH3D = False


def knn_search(
    pc: Tensor,
    k: int,
    chunk_size: int = 2048,
) -> tuple[Tensor, Tensor]:
    """Find K nearest neighbors within each point cloud `[B, N, 3]`."""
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
            d_chunk = torch.cdist(pc[:, start:end], pc, p=2.0)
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
    """Find up to `k` neighbors within `radius` for each point in `[B, N, 3]`."""
    bsz, n_pts, _ = pc.shape
    if n_pts == 0:
        return torch.empty((bsz, 0, 0), dtype=torch.long, device=pc.device)

    k_eff = min(k, n_pts)
    self_idx = (
        torch.arange(n_pts, device=pc.device, dtype=torch.long)
        .view(1, n_pts, 1)
        .expand(bsz, n_pts, k_eff)
    )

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
