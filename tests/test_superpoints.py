"""Unit tests for outdoor LiDAR geometric surface superpoints (PCA normals + LCCP convexity)."""

from __future__ import annotations

import torch

from trajseg.math.superpoints import build_geometric_superpoints, estimate_local_geometry
from trajseg.modeling.losses.point_smooth import PointSmoothLoss, _FusedDotNeighborAutograd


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


def test_fused_dot_neighbor_autograd_parity() -> None:
    torch.manual_seed(7)
    m, k_slots, k_nbr = 64, 8, 6
    raw = torch.randn(m, k_slots, requires_grad=True)
    raw_ref = raw.detach().clone().requires_grad_(True)
    nbr_idx = torch.randint(0, m, (m, k_nbr), dtype=torch.long)
    edge_w = torch.rand(m, k_nbr)

    probs = torch.softmax(raw, dim=-1)
    probs_ref = torch.softmax(raw_ref, dim=-1)

    loss_fused = _FusedDotNeighborAutograd.apply(probs, nbr_idx, edge_w)
    # Naive reference: sum_{i,j} w_{i,j} * (M_i · M_{nbr(i,j)})
    loss_ref = (probs_ref.unsqueeze(1) * probs_ref[nbr_idx]).sum(dim=-1).mul(edge_w).sum()

    assert torch.allclose(loss_fused, loss_ref, atol=1e-5, rtol=1e-5)
    loss_fused.backward()
    loss_ref.backward()
    assert raw.grad is not None and raw_ref.grad is not None
    assert (raw.grad - raw_ref.grad).abs().max().item() < 1e-5


def test_surface_aware_point_smooth_stops_cross_crease_gluing_and_repels() -> None:
    # Concave 90-deg crease: wall A (100 pts) meets wall B (100 pts) at (x=10, y=2).
    wall_a = _make_grid_plane((10.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), nu=10, nv=10, step=0.2)
    wall_b = _make_grid_plane((8.2, 2.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), nu=10, nv=10, step=0.2)
    pts = torch.cat([wall_a, wall_b], dim=0)
    n_a, n_b = wall_a.shape[0], wall_b.shape[0]

    # Cleanly separated masks: wall A -> slot 0, wall B -> slot 1
    sep_masks = torch.zeros((2, n_a + n_b), dtype=torch.float32)
    sep_masks[0, :n_a] = 1.0
    sep_masks[1, n_a:] = 1.0

    # Merged masks: both walls glued into slot 0
    merged_masks = torch.zeros((2, n_a + n_b), dtype=torch.float32)
    merged_masks[0, :] = 1.0

    euc_loss = PointSmoothLoss(
        w_knn=3.0, w_ball_q=1.0, knn_backend="spatial_hash",
        knn_loss_params={"k": 8, "radius": 0.36, "loss_norm": 1},
        ball_q_loss_params={"k": 16, "radius": 0.60, "loss_norm": 1},
        surface_aware=False,
    )
    surf_loss = PointSmoothLoss(
        w_knn=3.0, w_ball_q=1.0, knn_backend="spatial_hash",
        knn_loss_params={"k": 8, "radius": 0.36, "loss_norm": 1},
        ball_q_loss_params={"k": 16, "radius": 0.60, "loss_norm": 1},
        surface_aware=True, surface_normal_cos=0.82, surface_repulsion_weight=0.0,
    )
    surf_rep_loss = PointSmoothLoss(
        w_knn=3.0, w_ball_q=1.0, knn_backend="spatial_hash",
        knn_loss_params={"k": 8, "radius": 0.36, "loss_norm": 1},
        ball_q_loss_params={"k": 16, "radius": 0.60, "loss_norm": 1},
        surface_aware=True, surface_normal_cos=0.82, surface_concavity_thresh=0.10,
        surface_repulsion_weight=2.0,
    )

    val_euc_sep = float(euc_loss([pts], [sep_masks]).item())
    val_surf_sep = float(surf_loss([pts], [sep_masks]).item())
    assert val_euc_sep > 0.1, f"Expected Euclidean smooth to penalize separated crease, got {val_euc_sep}"
    assert val_surf_sep < val_euc_sep * 0.70, (
        f"Surface-aware smooth should substantially reduce cross-crease gluing ({val_surf_sep} vs {val_euc_sep})"
    )

    # With concave repulsion enabled, separated walls MUST have strictly lower loss than merged walls!
    val_rep_sep = float(surf_rep_loss([pts], [sep_masks]).item())
    val_rep_merged = float(surf_rep_loss([pts], [merged_masks]).item())
    assert val_rep_merged > val_rep_sep + 1e-3, (
        f"Concave repulsion should penalize merging across crease (merged={val_rep_merged} vs sep={val_rep_sep})"
    )
