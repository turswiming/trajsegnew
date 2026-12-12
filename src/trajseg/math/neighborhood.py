"""Pure-PyTorch & PyKeOps 3D spatial neighborhood primitives (KNN, ball query, gather)."""

from __future__ import annotations

import torch
from torch import Tensor

try:
    from pykeops.torch import LazyTensor as _KeOpsLazyTensor

    HAS_PYKEOPS = True
except ImportError:
    _KeOpsLazyTensor = None
    HAS_PYKEOPS = False

try:
    from pytorch3d.ops import ball_query as _p3d_ball_query
    from pytorch3d.ops import knn_gather as _p3d_knn_gather
    from pytorch3d.ops import knn_points as _p3d_knn_points

    HAS_PYTORCH3D = True
except ImportError:
    HAS_PYTORCH3D = False


def validate_knn_backend(backend: str) -> None:
    """Fail fast if the requested KNN backend is unknown or its dependency is missing."""
    if backend == "keops":
        if not HAS_PYKEOPS or _KeOpsLazyTensor is None:
            raise ImportError(
                "knn_backend='keops' requires `pykeops` (`pip install pykeops`), which is not installed."
            )
        return
    if backend == "pytorch3d":
        if not HAS_PYTORCH3D:
            raise ImportError(
                "knn_backend='pytorch3d' requires `pytorch3d`, which is not installed."
            )
        return
    if backend == "chunked":
        return
    raise ValueError(
        f"Unknown knn_backend '{backend}'. Expected 'keops', 'chunked', or 'pytorch3d'."
    )


def knn_search(
    pc: Tensor,
    k: int,
    *,
    backend: str = "chunked",
    chunk_size: int = 2048,
) -> tuple[Tensor, Tensor]:
    """Find exact K nearest neighbors within each point cloud `[B, N, 3]`.

    Args:
        pc: `[B, N, 3]` point coordinates.
        k: Number of nearest neighbors.
        backend: Strict backend selector (`"keops"`, `"chunked"`, or `"pytorch3d"`).
        chunk_size: Row chunk size for the `"chunked"` backend (`O(chunk_size * N)` memory).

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

    if backend == "keops":
        if not HAS_PYKEOPS or _KeOpsLazyTensor is None:
            raise ImportError(
                "knn_backend='keops' requires `pykeops` (`pip install pykeops`), which is not installed."
            )
        with torch.no_grad():
            pc32 = pc.float().contiguous()
            x_i = _KeOpsLazyTensor(pc32[:, :, None, :])  # [B, N, 1, 3]
            y_j = _KeOpsLazyTensor(pc32[:, None, :, :])  # [B, 1, N, 3]
            sq_dists_ij = ((x_i - y_j) ** 2).sum(dim=3)  # symbolic [B, N, N, 1], O(N) VRAM
            sq_dists, idx = sq_dists_ij.Kmin_argKmin(K=k_eff, dim=2)
            return sq_dists.clamp_min(0.0).sqrt().to(pc.dtype), idx.to(torch.long)

    if backend == "pytorch3d":
        if not HAS_PYTORCH3D:
            raise ImportError("knn_backend='pytorch3d' requires `pytorch3d`, which is not installed.")
        sq_dists, idx, _ = _p3d_knn_points(pc, pc, K=k_eff, return_nn=False)
        return sq_dists.clamp_min(0.0).sqrt(), idx.to(torch.long)

    if backend == "chunked":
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

    raise ValueError(f"Unknown knn_backend '{backend}'. Expected 'keops', 'chunked', or 'pytorch3d'.")


def ball_query_search(
    pc: Tensor,
    k: int,
    radius: float,
    *,
    backend: str = "chunked",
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

    if backend == "pytorch3d":
        if not HAS_PYTORCH3D:
            raise ImportError("knn_backend='pytorch3d' requires `pytorch3d`, which is not installed.")
        res = _p3d_ball_query(pc, pc, K=k_eff, radius=radius)
        idx = res.idx if hasattr(res, "idx") else res
        return torch.where(idx.to(torch.long) < 0, self_idx, idx.to(torch.long))

    dists, idx = knn_search(pc, k=k_eff, backend=backend, chunk_size=chunk_size)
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
