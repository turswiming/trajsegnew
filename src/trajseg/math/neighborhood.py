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
    if backend in {"chunked", "spatial_hash"}:
        return
    raise ValueError(
        f"Unknown knn_backend '{backend}'. Expected 'spatial_hash', 'chunked', 'keops', or 'pytorch3d'."
    )


_OFFSETS_27_CACHE: dict[torch.device, Tensor] = {}
_BITS_PER_AXIS = 18
_MAX_AXIS_CELL = (1 << _BITS_PER_AXIS) - 4
_MAX_BATCH_HASH = (1 << 9) - 1


def _get_offsets_27(device: torch.device) -> Tensor:
    cached = _OFFSETS_27_CACHE.get(device)
    if cached is not None:
        return cached
    vals: list[int] = []
    step_x = 1 << (2 * _BITS_PER_AXIS)
    step_y = 1 << _BITS_PER_AXIS
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                vals.append(dx * step_x + dy * step_y + dz)
    t = torch.tensor(vals, dtype=torch.long, device=device)
    _OFFSETS_27_CACHE[device] = t
    return t


@torch.no_grad()
def radius_knn_batch(
    pcs: list[Tensor] | tuple[Tensor, ...],
    k: int,
    max_radius: float,
    *,
    max_cell_pts: int = 64,
    max_cand_pts: int = 512,
    cell_chunk: int = 8192,
) -> tuple[Tensor, Tensor]:
    """Exact batched radius-bounded KNN across variable-length clouds via 3D collision-free spatial hashing.

    Every neighbor within Euclidean distance `<= max_radius` in the same sample is guaranteed to
    be found with exact Euclidean distance and sorted order (100% identical to global `O(N^2)`
    `cdist` for all neighbors with `d <= max_radius`). Slots beyond available 27-cell neighbors
    receive distance `+inf` and self-index.

    Args:
        pcs: Non-empty point/voxel clouds `[N_b, 3]` (all on the same device).
        k: Maximum number of nearest neighbors per point.
        max_radius: Positive cutoff radius (`cell_size = max_radius * 1.0001` avoids 1-ULP jumps).

    Returns:
        dists: `[M, k_eff]` float32 Euclidean distances (`M = sum_b N_b`).
        nbr_idx: `[M, k_eff]` int64 global indices into the concatenated `[0, M)` batch.
    """
    if not pcs:
        return torch.empty((0, 0)), torch.empty((0, 0), dtype=torch.long)

    device = pcs[0].device
    sizes = [int(p.shape[0]) for p in pcs]
    m_total = sum(sizes)
    if m_total == 0:
        return (
            torch.empty((0, 0), dtype=torch.float32, device=device),
            torch.empty((0, 0), dtype=torch.long, device=device),
        )

    k_eff = min(int(k), max(m_total, 1))
    if max_radius <= 0.0 or len(pcs) > _MAX_BATCH_HASH:
        return _fallback_chunked_batch(pcs, k_eff, device)

    all_pts = torch.cat([p.to(device=device, dtype=torch.float32) for p in pcs], dim=0)
    finite_mask = torch.isfinite(all_pts).all(dim=-1)
    if not bool(finite_mask.all().item()):
        return _fallback_chunked_batch(pcs, k_eff, device)

    min_xyz = all_pts.min(dim=0).values
    max_xyz = all_pts.max(dim=0).values
    cell_size = float(max_radius) * 1.0001
    max_span_cells = int(torch.ceil((max_xyz - min_xyz).max() / cell_size).item()) + 2
    if max_span_cells >= _MAX_AXIS_CELL:
        return _fallback_chunked_batch(pcs, k_eff, device)

    counts_per_sample = torch.tensor(sizes, dtype=torch.long, device=device)
    batch_ids = torch.repeat_interleave(
        torch.arange(len(pcs), dtype=torch.long, device=device), counts_per_sample
    )
    coords = torch.floor((all_pts - min_xyz) / cell_size).to(torch.long) + 1
    keys = (
        (batch_ids << (3 * _BITS_PER_AXIS))
        | (coords[:, 0] << (2 * _BITS_PER_AXIS))
        | (coords[:, 1] << _BITS_PER_AXIS)
        | coords[:, 2]
    )

    perm = torch.argsort(keys)
    sorted_keys = keys[perm]
    sorted_pts = all_pts[perm]

    unique_keys, counts = torch.unique_consecutive(sorted_keys, return_counts=True)
    num_cells = int(unique_keys.shape[0])
    cell_ends = counts.cumsum(0)
    cell_starts = cell_ends - counts

    offsets_27 = _get_offsets_27(device)
    nbr_keys = unique_keys.unsqueeze(1) + offsets_27.unsqueeze(0)  # [U, 27]
    pos = torch.searchsorted(unique_keys, nbr_keys.reshape(-1)).clamp(max=max(num_cells - 1, 0)).view(num_cells, 27)
    found = unique_keys[pos] == nbr_keys
    nbr_counts = torch.where(found, counts[pos], 0)
    nbr_starts = torch.where(found, cell_starts[pos], 0)
    tot_cand = nbr_counts.sum(dim=1)

    sorted_out_dists = torch.full((m_total, k_eff), float("inf"), dtype=torch.float32, device=device)
    sorted_out_idx = (
        torch.arange(m_total, dtype=torch.long, device=device)
        .unsqueeze(1)
        .expand(m_total, k_eff)
        .clone()
    )

    fast_mask = (counts <= max_cell_pts) & (tot_cand <= max_cand_pts)
    fast_cells = torch.nonzero(fast_mask, as_tuple=False).squeeze(-1)
    num_fast = int(fast_cells.numel())

    if num_fast > 0:
        for st in range(0, num_fast, cell_chunk):
            u_idx = fast_cells[st : min(st + cell_chunk, num_fast)]
            uc = int(u_idx.shape[0])
            c_counts = counts[u_idx]
            c_starts = cell_starts[u_idx]
            c_nbr_counts = nbr_counts[u_idx]
            c_nbr_starts = nbr_starts[u_idx]

            q_max = int(c_counts.max().item())
            cand_max = int(tot_cand[u_idx].max().item())
            if q_max == 0 or cand_max == 0:
                continue

            q_slot = torch.arange(q_max, dtype=torch.long, device=device).unsqueeze(0)  # [1, q_max]
            valid_q = q_slot < c_counts.unsqueeze(1)  # [Uc, q_max]
            q_sorted_idx = (c_starts.unsqueeze(1) + q_slot).clamp(max=m_total - 1)
            q_pts = sorted_pts[q_sorted_idx]  # [Uc, q_max, 3]

            cum_c = c_nbr_counts.cumsum(dim=1)  # [Uc, 27]
            c_tot = cum_c[:, -1:]  # [Uc, 1]
            cand_slot = torch.arange(cand_max, dtype=torch.long, device=device).unsqueeze(0)  # [1, cand_max]
            which_27 = torch.searchsorted(
                cum_c.contiguous(), cand_slot.expand(uc, -1).contiguous(), right=True
            ).clamp(max=26)
            prev_cum = torch.where(
                which_27 > 0, cum_c.gather(1, (which_27 - 1).clamp_min(0)), 0
            )
            local_off = cand_slot - prev_cum
            cand_sorted_idx = (c_nbr_starts.gather(1, which_27) + local_off).clamp(max=m_total - 1)
            valid_cand = cand_slot < c_tot  # [Uc, cand_max]
            cand_pts = sorted_pts[cand_sorted_idx]  # [Uc, cand_max, 3]

            d_mat = torch.cdist(
                q_pts, cand_pts, p=2.0, compute_mode="donot_use_mm_for_euclid_dist"
            )  # [Uc, q_max, cand_max]
            d_mat.masked_fill_(~valid_cand.unsqueeze(1), float("inf"))

            k_sub = min(k_eff, cand_max)
            top_d, top_pos = torch.topk(d_mat, k=k_sub, dim=-1, largest=False, sorted=True)
            win_idx = cand_sorted_idx.unsqueeze(1).expand(-1, q_max, -1).gather(2, top_pos)
            self_rep = q_sorted_idx.unsqueeze(-1).expand_as(win_idx)
            win_idx = torch.where(torch.isfinite(top_d), win_idx, self_rep)

            q_flat = q_sorted_idx[valid_q]
            sorted_out_dists[q_flat, :k_sub] = top_d[valid_q]
            sorted_out_idx[q_flat, :k_sub] = win_idx[valid_q]

    if num_fast < num_cells:
        overflow_cells = torch.nonzero(~fast_mask, as_tuple=False).squeeze(-1).tolist()
        for u in overflow_cells:
            qs = int(cell_starts[u].item())
            qe = int(cell_ends[u].item())
            if qe <= qs:
                continue
            ns_list = nbr_starts[u].tolist()
            nc_list = nbr_counts[u].tolist()
            cand_parts = [
                torch.arange(s_i, s_i + c_i, dtype=torch.long, device=device)
                for s_i, c_i in zip(ns_list, nc_list, strict=True)
                if c_i > 0
            ]
            if not cand_parts:
                continue
            cand_s_idx = torch.cat(cand_parts, dim=0)
            cand_pts_u = sorted_pts[cand_s_idx]
            k_sub = min(k_eff, int(cand_s_idx.shape[0]))
            for sub_s in range(qs, qe, 2048):
                sub_e = min(sub_s + 2048, qe)
                d_sub = torch.cdist(
                    sorted_pts[sub_s:sub_e],
                    cand_pts_u,
                    p=2.0,
                    compute_mode="donot_use_mm_for_euclid_dist",
                )
                top_d, top_pos = torch.topk(d_sub, k=k_sub, dim=-1, largest=False, sorted=True)
                sorted_out_dists[sub_s:sub_e, :k_sub] = top_d
                sorted_out_idx[sub_s:sub_e, :k_sub] = cand_s_idx[top_pos]

    out_dists = torch.empty_like(sorted_out_dists)
    out_idx = torch.empty_like(sorted_out_idx)
    out_dists[perm] = sorted_out_dists
    out_idx[perm] = perm[sorted_out_idx]
    return out_dists, out_idx


@torch.no_grad()
def _fallback_chunked_batch(
    pcs: list[Tensor] | tuple[Tensor, ...],
    k_eff: int,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    dists_parts: list[Tensor] = []
    idx_parts: list[Tensor] = []
    offset = 0
    for p in pcs:
        n_b = int(p.shape[0])
        if n_b == 0:
            continue
        p_b = p.to(device=device, dtype=torch.float32).unsqueeze(0)
        d_b, i_b = knn_search(p_b, k=k_eff, backend="chunked")
        k_b = d_b.shape[-1]
        if k_b < k_eff:
            pad_d = torch.full((n_b, k_eff - k_b), float("inf"), dtype=torch.float32, device=device)
            pad_i = (
                torch.arange(offset, offset + n_b, dtype=torch.long, device=device)
                .unsqueeze(1)
                .expand(n_b, k_eff - k_b)
            )
            dists_parts.append(torch.cat([d_b[0], pad_d], dim=1))
            idx_parts.append(torch.cat([i_b[0] + offset, pad_i], dim=1))
        else:
            dists_parts.append(d_b[0])
            idx_parts.append(i_b[0] + offset)
        offset += n_b
    return torch.cat(dists_parts, dim=0), torch.cat(idx_parts, dim=0)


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

    if backend == "spatial_hash":
        # Standalone `[B, N, 3]` call without an explicit cutoff uses scene span or `ball_query_search`.
        span = float((pc.detach().max() - pc.detach().min()).clamp_min(1.0).item())
        d_cat, i_cat = radius_knn_batch([pc[b] for b in range(bsz)], k=k_eff, max_radius=span)
        dists = d_cat.view(bsz, n_pts, k_eff).to(pc.dtype)
        offsets = (
            torch.arange(bsz, device=pc.device, dtype=torch.long).view(bsz, 1, 1) * n_pts
        )
        return dists, i_cat.view(bsz, n_pts, k_eff) - offsets

    raise ValueError(
        f"Unknown knn_backend '{backend}'. Expected 'spatial_hash', 'keops', 'chunked', or 'pytorch3d'."
    )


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

    if backend == "spatial_hash":
        d_cat, i_cat = radius_knn_batch([pc[b] for b in range(bsz)], k=k_eff, max_radius=radius)
        offsets = (
            torch.arange(bsz, device=pc.device, dtype=torch.long).view(bsz, 1, 1) * n_pts
        )
        local_idx = i_cat.view(bsz, n_pts, k_eff) - offsets
        return torch.where(d_cat.view(bsz, n_pts, k_eff) <= radius, local_idx, self_idx)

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
