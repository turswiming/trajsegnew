"""Unit tests for outdoor LiDAR geometric surface superpoints (PCA normals + LCCP convexity)."""

from __future__ import annotations

import torch

from trajseg.math.superpoints import build_geometric_superpoints, estimate_local_geometry


def _make_grid_plane(
    origin: tuple[float, float, float],
    u_axis: tuple[float, float, float],
    v_axis: tuple[float, float, float],
    nu: int = 10,
    nv: int = 10,
    step: float = 0.2,
) -> torch.Tensor:
    u = torch.arange(nu, dtype=torch.float32) * step
    v = torch.arange(nv, dtype=torch.float32) * step
    uu, vv = torch.meshgrid(u, v, indexing="ij")
    o = torch.tensor(origin, dtype=torch.float32)
    ua = torch.tensor(u_axis, dtype=torch.float32)
    va = torch.tensor(v_axis, dtype=torch.float32)
    pts = o + uu.reshape(-1, 1) * ua + vv.reshape(-1, 1) * va
    return pts


def test_estimate_local_geometry_sensor_oriented_normals() -> None:
    # Vertical wall at x = 10 facing sensor at origin -> normal should point toward (-1, 0, 0).
    wall = _make_grid_plane((10.0, -1.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), nu=11, nv=11)
    normals, planarity, linearity, counts = estimate_local_geometry([wall], k_pca=16, r_pca=0.85)
    assert normals.shape == wall.shape
    assert float(normals[:, 0].mean().item()) < -0.95
    assert float(planarity.mean().item()) > 0.95
    assert float(linearity[60].item()) < 0.30
    assert int(counts.min().item()) >= 6


def test_lccp_splits_concave_car_wall_crease_but_keeps_convex_car_corner() -> None:
    # 1) Concave corner facing sensor at origin (0,0,0):
    #    Wall A at x=10, y in [0, 2], z in [0, 2] (normal ~ -x)
    #    Wall B at y=2, x in [8, 10], z in [0, 2] (normal ~ -y)
    #    They meet at concave crease (x=10, y=2).
    wall_a = _make_grid_plane((10.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), nu=10, nv=10, step=0.2)
    wall_b = _make_grid_plane((8.2, 2.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), nu=10, nv=10, step=0.2)
    concave_pts = torch.cat([wall_a, wall_b], dim=0)

    euc_ids, euc_n, _ = build_geometric_superpoints(concave_pts, mode="euclidean", r_edge=0.45)
    lccp_ids, lccp_n, _ = build_geometric_superpoints(
        concave_pts, mode="lccp", r_edge=0.45, normal_cos_thresh=0.85, concavity_thresh=0.10
    )
    assert euc_n == 1, f"Euclidean should glue touching concave walls, got {euc_n}"
    # Interior of wall_a (index 55) and interior of wall_b (index 155) must be separated by LCCP!
    assert lccp_n >= 2
    assert lccp_ids[55] != lccp_ids[155], "LCCP failed to split concave 90-degree crease!"

    # 2) Convex corner facing sensor at origin (0,0,0):
    #    Car front face at x=8, y in [0, 2], z in [0, 2] (normal ~ -x)
    #    Car side door at y=0, x in [8.2, 10], z in [0, 2] (normal ~ -y)
    #    They meet at convex edge (x=8, y=0) facing the sensor!
    front = _make_grid_plane((8.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), nu=10, nv=10, step=0.2)
    side = _make_grid_plane((8.2, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), nu=10, nv=10, step=0.2)
    convex_pts = torch.cat([front, side], dim=0)

    norm_ids, norm_n, _ = build_geometric_superpoints(
        convex_pts, mode="normal", r_edge=0.45, normal_cos_thresh=0.85
    )
    lccp_c_ids, lccp_c_n, _ = build_geometric_superpoints(
        convex_pts, mode="lccp", r_edge=0.45, normal_cos_thresh=0.85, convex_allow_thresh=0.15
    )
    assert norm_ids[55] != norm_ids[155], "Pure normal mode should split 90-deg convex corner"
    assert lccp_c_ids[55] == lccp_c_ids[155], f"LCCP should preserve convex vehicle corner (got {lccp_c_n} comps)"
