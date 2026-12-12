"""Tests for pure-PyTorch spatial operators and configuration SSOT."""

from __future__ import annotations

import torch

from trajseg.config import compute_grid_size, load_config
from trajseg.geometry.ops import (
    ball_query_search,
    dynamic_scatter,
    dynamic_voxelize,
    gather_neighbors,
    knn_search,
)


def test_compute_grid_size_matches_range() -> None:
    grid = compute_grid_size([-51.2, -51.2, -3.0, 51.2, 51.2, 4.2], [0.2, 0.2, 0.2])
    assert grid == [512, 512, 36]


def test_load_config_overrides() -> None:
    cfg = load_config(overrides=["training.batch_size=4", "data.num_segments=16"])
    assert cfg.training.batch_size == 4
    assert cfg.data.num_segments == 16


def test_dynamic_voxelize_and_scatter_mean_max() -> None:
    pc_range = [-10.0, -10.0, -3.0, 10.0, 10.0, 3.0]
    voxel_size = [1.0, 1.0, 1.0]
    pts = torch.tensor(
        [
            [0.1, 0.2, 0.3],  # same voxel
            [0.9, 0.8, 0.7],  # same voxel
            [2.1, 0.1, -0.5],  # different voxel
            [15.0, 0.0, 0.0],  # out of bounds -> filtered
            [float("nan"), 0.0, 0.0],  # NaN -> filtered
        ],
        dtype=torch.float32,
    )
    valid_pts, voxel_coords_zyx, valid_idx = dynamic_voxelize(pts, voxel_size, pc_range)
    assert valid_pts.shape == (3, 3)
    assert valid_idx.tolist() == [0, 1, 2]
    assert voxel_coords_zyx.shape == (3, 3)
    assert torch.equal(voxel_coords_zyx[0], voxel_coords_zyx[1])
    assert not torch.equal(voxel_coords_zyx[0], voxel_coords_zyx[2])

    feats = torch.tensor([[1.0, 4.0], [3.0, 2.0], [5.0, 6.0]])
    mean_v, unique_c, inv = dynamic_scatter(feats, voxel_coords_zyx, reduce="mean")
    max_v, _, _ = dynamic_scatter(feats, voxel_coords_zyx, reduce="max")
    assert unique_c.shape == (2, 3)
    assert torch.allclose(mean_v[inv[0]], torch.tensor([2.0, 3.0]))
    assert torch.allclose(max_v[inv[0]], torch.tensor([3.0, 4.0]))
    assert torch.allclose(mean_v[inv[2]], torch.tensor([5.0, 6.0]))


def test_knn_and_ball_query_fallback() -> None:
    pc = torch.tensor([[[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [5.0, 0.0, 0.0]]])
    dists, idx = knn_search(pc, k=2)
    assert dists.shape == (1, 3, 2)
    assert idx[0, 0].tolist() == [0, 1]
    assert torch.allclose(dists[0, 0], torch.tensor([0.0, 0.1]), atol=1e-5)

    ball_idx = ball_query_search(pc, k=3, radius=0.5)
    # Point 2 at x=5.0 has no neighbor within 0.5m, so all slots map to itself (2)
    assert ball_idx[0, 2].tolist() == [2, 2, 2]

    feats = torch.arange(6, dtype=torch.float32).view(1, 3, 2)
    gathered = gather_neighbors(feats, idx)
    assert gathered.shape == (1, 2, 3, 2)
