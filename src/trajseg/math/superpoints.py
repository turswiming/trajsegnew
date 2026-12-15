"""Outdoor LiDAR geometric surface superpoints (PCA normals + LCCP convexity).

Provides fast, vectorized 3D local geometry estimation (`estimate_local_geometry`) using our exact
spatial-hash `radius_knn_batch` and surface-aware graph construction (`build_geometric_superpoints`)
designed to prevent foreground under-segmentation (separating parked vehicles from walls, curbs,
and adjacent vehicles across concave creases) while preserving intra-object surface continuity.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from torch import Tensor

from trajseg.math.neighborhood import radius_knn_batch


@torch.no_grad()
def estimate_local_geometry(
    pcs: list[Tensor] | tuple[Tensor, ...],
    *,
    k_pca: int = 16,
    r_pca: float = 0.85,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Estimate sensor-oriented surface normals and PCA shape descriptors for batched 3D clouds.

    Args:
        pcs: Sequence of `[N_b, 3]` tensors (e.g. non-ground 0.2m voxel centroids).
        k_pca: Number of nearest neighbors for local covariance PCA.
        r_pca: Radius bound (meters) for PCA neighborhood.

    Returns:
        Tuple `(normals, planarity, linearity, valid_counts)` concatenated across the batch `[M, ...]`:
        - `normals`: `[M, 3]` unit surface normals oriented toward the LiDAR sensor origin `(0, 0, 0)`.
        - `planarity`: `[M]` in `[0, 1]`, `(λ2 - λ3) / (λ1 + ε)` (high on flat/curved vehicle panels).
        - `linearity`: `[M]` in `[0, 1]`, `(λ1 - λ2) / (λ1 + ε)` (high on poles/edges).
        - `valid_counts`: `[M]` number of valid neighbors within `r_pca`.
    """
    if not pcs:
        empty = torch.empty((0, 3), dtype=torch.float32)
        empty1 = torch.empty((0,), dtype=torch.float32)
        return empty, empty1, empty1, empty1.long()

    device = pcs[0].device
    all_pts = torch.cat([p.to(device=device, dtype=torch.float32) for p in pcs], dim=0)
    m = int(all_pts.shape[0])
    if m == 0:
        empty = torch.empty((0, 3), dtype=torch.float32, device=device)
        empty1 = torch.empty((0,), dtype=torch.float32, device=device)
        return empty, empty1, empty1, empty1.long()

    dists, idx = radius_knn_batch(pcs, k=k_pca, max_radius=r_pca)
    valid = (dists <= r_pca) & torch.isfinite(dists)
    valid_counts = valid.sum(dim=1)  # [M]

    safe_idx = idx.clamp(min=0, max=m - 1)
    nbr_pts = all_pts[safe_idx]  # [M, K, 3]
    w = valid.to(torch.float32).unsqueeze(-1)  # [M, K, 1]
    denom = w.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean = (nbr_pts * w).sum(dim=1, keepdim=True) / denom
    diff = (nbr_pts - mean) * w  # [M, K, 3]

    # Local 3x3 covariance matrices [M, 3, 3]
    cov = torch.bmm(diff.transpose(1, 2), diff) / denom.clamp_min(1.0)
    # Chunked 3x3 symmetric eigendecomposition avoids cuSOLVER giant workspace allocations on large M
    eye = torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0)
    eigvals_list: list[Tensor] = []
    eigvecs_list: list[Tensor] = []
    chunk = 8192
    for s in range(0, m, chunk):
        ev, evec = torch.linalg.eigh(cov[s : s + chunk] + 1e-6 * eye)
        eigvals_list.append(ev)
        eigvecs_list.append(evec)
    eigvals = torch.cat(eigvals_list, dim=0)
    eigvecs = torch.cat(eigvecs_list, dim=0)
    # `eigh` returns ascending eigenvalues: λ3 <= λ2 <= λ1
    l3 = eigvals[:, 0].clamp_min(0.0)
    l2 = eigvals[:, 1].clamp_min(0.0)
    l1 = eigvals[:, 2].clamp_min(1e-6)

    normals = eigvecs[:, :, 0]  # [M, 3], unit eigenvector for smallest eigenvalue λ3
    # Orient every normal toward the ego-LiDAR origin `(0, 0, 0)` so `n · (-p) >= 0`
    view_dot = -(normals * all_pts).sum(dim=-1, keepdim=True)
    normals = torch.where(view_dot < 0.0, -normals, normals)
    normals = normals / normals.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    trace = (l1 + l2 + l3).clamp_min(1e-6)
    # Surface flatness `1 - 3 * λ3 / (λ1 + λ2 + λ3)` stays ~1.0 even along plane edges (where λ2 < λ1)
    # and drops specifically at noisy 3D blobs or sharp creases where λ3 > 0.
    planarity = (1.0 - 3.0 * (l3 / trace)).clamp(0.0, 1.0)
    linearity = ((l1 - l2) / l1).clamp(0.0, 1.0)

    # Zero out unreliable descriptors when neighborhood has fewer than 4 points
    low_support = valid_counts < 4
    planarity = torch.where(low_support, torch.zeros_like(planarity), planarity)
    linearity = torch.where(low_support, torch.zeros_like(linearity), linearity)

    return normals, planarity, linearity, valid_counts


@torch.no_grad()
def build_geometric_superpoints(
    pts: Tensor,
    *,
    mode: str = "lccp",
    k_pca: int = 16,
    r_pca: float = 0.85,
    k_edge: int = 16,
    r_edge: float = 0.55,
    sparse_r_edge: float = 0.45,
    normal_cos_thresh: float = 0.82,
    concavity_thresh: float = 0.12,
    convex_allow_thresh: float = 0.20,
    planarity_thresh: float = 0.25,
    sparse_count_thresh: int = 6,
) -> tuple[np.ndarray, int, dict[str, Tensor]]:
    """Partition a single-frame non-ground 3D voxel/point cloud into geometric surface superpoints.

    Modes:
        - `"euclidean"`: Pure 3D Euclidean connected components within `r_edge`.
        - `"normal"`: Euclidean + sensor-oriented normal cosine similarity (`cos >= normal_cos_thresh`).
        - `"lccp"`: Locally Convex Connected Patches — breaks concave creases between touching objects
          (`(n_j - n_i) · d_ij < -concavity_thresh`), preserves smooth surfaces (`cos >= normal_cos_thresh`)
          and convex vehicle corners (`(n_j - n_i) · d_ij >= convex_allow_thresh`), and gracefully falls
          back to tighter Euclidean connectivity (`sparse_r_edge`) ONLY on genuinely sparse far-range
          regions (`valid_counts < sparse_count_thresh`), never bridging dense concave creases.

    Returns:
        `(sp_ids [N] int32, num_superpoints, geom_dict)` where `geom_dict` holds `normals`, `planarity`,
        `linearity`.
    """
    n = int(pts.shape[0])
    if n == 0:
        return np.zeros((0,), dtype=np.int32), 0, {}

    pts_f = pts.to(dtype=torch.float32)
    normals, planarity, linearity, valid_counts = estimate_local_geometry(
        [pts_f], k_pca=k_pca, r_pca=r_pca
    )

    dists, idx = radius_knn_batch([pts_f], k=k_edge, max_radius=r_edge)
    src = torch.arange(n, device=pts_f.device, dtype=torch.long).unsqueeze(1).expand_as(idx)
    valid = (dists <= r_edge) & torch.isfinite(dists) & (idx != src) & (idx >= 0) & (idx < n)

    if mode == "euclidean":
        keep = valid
    elif mode in {"normal", "lccp"}:
        n_i = normals.unsqueeze(1)  # [N, 1, 3]
        n_j = normals[idx.clamp(0, n - 1)]  # [N, K, 3]
        cos_n = (n_i * n_j).sum(dim=-1)  # [N, K]

        p_i = pts_f.unsqueeze(1)
        p_j = pts_f[idx.clamp(0, n - 1)]
        d_ij = (p_j - p_i) / dists.clamp_min(1e-5).unsqueeze(-1)
        # With sensor-facing normals, `(n_j - n_i) · d_ij > 0` on convex corners and `< 0` on concave creases.
        convexity = ((n_j - n_i) * d_ij).sum(dim=-1)

        both_dense = (valid_counts.unsqueeze(1) >= sparse_count_thresh) & (
            valid_counts[idx.clamp(0, n - 1)] >= sparse_count_thresh
        )
        sparse_ok = (~both_dense) & (dists <= sparse_r_edge)
        planar_ok_gate = (planarity.unsqueeze(1) >= planarity_thresh) & (
            planarity[idx.clamp(0, n - 1)] >= planarity_thresh
        )

        if mode == "normal":
            geom_ok = both_dense & planar_ok_gate & (cos_n >= normal_cos_thresh)
        else:
            not_concave = convexity >= -concavity_thresh
            smooth_or_convex = (cos_n >= normal_cos_thresh) | (convexity >= convex_allow_thresh)
            geom_ok = both_dense & not_concave & smooth_or_convex

        keep = valid & (geom_ok | sparse_ok)
    else:
        raise ValueError(f"Unknown superpoint mode '{mode}'. Expected 'euclidean', 'normal', or 'lccp'.")

    src_np = src[keep].cpu().numpy()
    dst_np = idx[keep].cpu().numpy()
    data = np.ones(src_np.shape[0], dtype=np.int8)
    adj = csr_matrix((data, (src_np, dst_np)), shape=(n, n))
    # Symmetrize so undirected components require mutual or symmetric connection (use mutual for clean cuts!)
    adj_sym = adj.multiply(adj.T) if mode == "lccp" else (adj + adj.T)
    n_comp, labels = connected_components(adj_sym, directed=False, return_labels=True)

    return labels.astype(np.int32), int(n_comp), {
        "normals": normals,
        "planarity": planarity,
        "linearity": linearity,
        "valid_counts": valid_counts,
    }
