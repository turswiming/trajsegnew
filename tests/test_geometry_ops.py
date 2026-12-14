"""Tests for pure-PyTorch spatial operators and configuration SSOT."""

from __future__ import annotations

import torch

from trajseg.core import PointBatch, SegPrediction, compute_grid_size, load_config
from trajseg.math import (
    ball_query_search,
    dynamic_scatter,
    dynamic_voxelize,
    gather_neighbors,
    knn_search,
    radius_knn_batch,
)
from trajseg.modeling.losses.point_smooth import BallQLoss, KnnLoss, PointSmoothLoss
from trajseg.modeling.losses.supervised import SupervisedHungarianLoss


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


def test_radius_knn_batch_exact_parity_including_overflow_cells() -> None:
    torch.manual_seed(42)
    # Scene 0: sparse 0.2m-like surface cloud; Scene 1: dense cluster triggering overflow path; Scene 2: tiny (< k)
    pc0 = torch.randn(180, 3) * 2.0
    pc1 = torch.randn(90, 3) * 0.25
    pc2 = torch.tensor([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.59999, 0.0, 0.0], [5.0, 5.0, 5.0]])
    pcs = [pc0, pc1, pc2]
    k = 16
    r_max = 0.6

    # Force small max_cell_pts=4, max_cand_pts=20 so both fast vectorized & overflow paths execute
    d_hash, i_hash = radius_knn_batch(pcs, k=k, max_radius=r_max, max_cell_pts=4, max_cand_pts=20)

    offset = 0
    for pc in pcs:
        n_b = pc.shape[0]
        exact_pw = torch.cdist(
            pc.unsqueeze(0),
            pc.unsqueeze(0),
            p=2.0,
            compute_mode="donot_use_mm_for_euclid_dist",
        )[0]
        d_ref_b, i_ref_b = torch.topk(exact_pw, k=min(k, n_b), dim=-1, largest=False, sorted=True)
        k_b = d_ref_b.shape[1]
        d_sub = d_hash[offset : offset + n_b, :k_b]
        i_sub = i_hash[offset : offset + n_b, :k_b]
        # Every index must stay strictly inside [offset, offset + n_b) (zero cross-batch leakage)
        assert int(i_sub.min()) >= offset
        assert int(i_sub.max()) < offset + n_b
        # For every slot where true global distance <= r_max, spatial_hash distance & index match identically
        within = d_ref_b <= r_max
        assert torch.allclose(d_sub[within], d_ref_b[within], atol=1e-6)
        assert torch.equal(i_sub[within] - offset, i_ref_b[within])
        # No neighbor returned outside r_max may falsely claim distance <= r_max
        assert torch.equal(d_sub <= r_max, within)
        offset += n_b


def test_fused_point_smooth_loss_and_backward_exact_parity() -> None:
    torch.manual_seed(123)
    pcs = [
        torch.randn(120, 3) * 1.2,
        torch.empty((0, 3)),  # empty cloud edge case
        torch.randn(6, 3) * 0.2,  # n_pts < k_max edge case
        torch.randn(85, 3) * 0.8,
    ]
    raw_logits = [
        torch.randn(16, 120, requires_grad=True),
        torch.empty((16, 0), requires_grad=True),
        torch.randn(16, 6, requires_grad=True),
        torch.randn(16, 85, requires_grad=True),
    ]
    masks_fused = [torch.softmax(lg, dim=0) for lg in raw_logits]

    ps_hash = PointSmoothLoss(
        w_knn=3.0,
        w_ball_q=1.0,
        knn_backend="spatial_hash",
        knn_loss_params={"k": 8, "radius": 0.36, "loss_norm": 1},
        ball_q_loss_params={"k": 16, "radius": 0.60, "loss_norm": 1},
    )
    loss_fused = ps_hash(pcs, masks_fused)
    loss_fused.backward()
    grads_fused = [lg.grad.detach().clone() for lg in raw_logits if lg.numel() > 0]

    # Reference unfused eager computation via standalone KnnLoss + BallQLoss + chunked cdist
    for lg in raw_logits:
        lg.grad = None
    masks_ref = [torch.softmax(lg, dim=0) for lg in raw_logits]
    knn_ref = KnnLoss(k=8, radius=0.36, loss_norm=1)
    ball_ref = BallQLoss(k=16, radius=0.60, loss_norm=1)
    ref_losses = []
    for pc, m in zip(pcs, masks_ref, strict=True):
        if pc.shape[0] == 0:
            continue
        pc_b = pc.unsqueeze(0)
        m_b = m.permute(1, 0).unsqueeze(0)
        pre = knn_search(pc_b, k=16, backend="chunked")
        ref_losses.append(3.0 * knn_ref(pc_b, m_b, precomputed=pre) + 1.0 * ball_ref(pc_b, m_b, precomputed=pre))
    loss_ref = torch.stack(ref_losses).mean()
    loss_ref.backward()
    grads_ref = [lg.grad.detach().clone() for lg in raw_logits if lg.numel() > 0]

    assert torch.allclose(loss_fused.detach(), loss_ref.detach(), atol=1e-5, rtol=1e-5)
    for gf, gr in zip(grads_fused, grads_ref, strict=True):
        assert torch.allclose(gf, gr, atol=1e-5, rtol=1e-5)

    # Also verify non-L1 fallback path with spatial_hash matches chunked
    ps_l2_hash = PointSmoothLoss(
        knn_backend="spatial_hash",
        knn_loss_params={"k": 8, "radius": 0.36, "loss_norm": 2},
        ball_q_loss_params={"k": 16, "radius": 0.60, "loss_norm": 2},
    )
    ps_l2_chunk = PointSmoothLoss(
        knn_backend="chunked",
        knn_loss_params={"k": 8, "radius": 0.36, "loss_norm": 2},
        ball_q_loss_params={"k": 16, "radius": 0.60, "loss_norm": 2},
    )
    assert torch.allclose(
        ps_l2_hash(pcs, [m.detach() for m in masks_ref]),
        ps_l2_chunk(pcs, [m.detach() for m in masks_ref]),
        atol=1e-5,
    )


def test_voxel_compressed_supervised_hungarian_loss_exact_parity() -> None:
    import sys
    from pathlib import Path

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from supervised_oracle_check import hungarian_balanced_ce_loss

    torch.manual_seed(99)
    # 2 scenes with mixed GT instances inside shared voxels + ignored small GT (< 10 pts) + eval_mask
    n0, v0, k_slots = 80, 25, 8
    p2v0 = torch.randint(0, v0, (n0,))
    valid_idx0 = torch.arange(n0)
    gt0 = torch.tensor([-1] * 35 + [0] * 20 + [1] * 18 + [2] * 7, dtype=torch.long)
    ev0 = torch.ones(n0, dtype=torch.bool)
    ev0[:3] = False

    n1, v1 = 60, 18
    p2v1 = torch.randint(0, v1, (n1,))
    valid_idx1 = torch.arange(n1)
    gt1 = torch.tensor([-1] * 30 + [5] * 25 + [9] * 5, dtype=torch.long)
    ev1 = torch.ones(n1, dtype=torch.bool)

    v_lg0 = torch.randn(k_slots, v0, requires_grad=True)
    v_lg1 = torch.randn(k_slots, v1, requires_grad=True)
    aux_lg0 = torch.randn(k_slots, v0, requires_grad=True)
    aux_lg1 = torch.randn(k_slots, v1, requires_grad=True)

    full_lg0 = v_lg0[:, p2v0]
    full_lg1 = v_lg1[:, p2v1]
    pred = SegPrediction(
        mask_logits=[full_lg0.detach(), full_lg1.detach()],
        pred_masks=[torch.softmax(full_lg0.detach(), dim=0), torch.softmax(full_lg1.detach(), dim=0)],
        valid_masks=[torch.ones(n0, dtype=torch.bool), torch.ones(n1, dtype=torch.bool)],
        voxel_points=[torch.zeros(v0, 3), torch.zeros(v1, 3)],
        voxel_pred_masks=[torch.softmax(v_lg0.detach(), dim=0), torch.softmax(v_lg1.detach(), dim=0)],
        point_to_voxel=[p2v0, p2v1],
        valid_point_idxes=[valid_idx0, valid_idx1],
        aux_voxel_logits=[[aux_lg0, aux_lg1]],
        voxel_logits=[v_lg0, v_lg1],
    )
    batch = PointBatch(
        points=[torch.zeros(n0, 3), torch.zeros(n1, 3)],
        instance_labels=[gt0, gt1],
        eval_masks=[ev0, ev1],
    )

    sup_loss_fn = SupervisedHungarianLoss(
        min_points=10,
        point_ce_weight=0.8,
        dice_weight=0.5,
        aux_weight=0.5,
        unmatched_mass_weight=0.10,
        unmatched_warmup_steps=0,
    )
    loss_vox, _ = sup_loss_fn(pred, batch, step=10, include_aux=True)
    loss_vox.backward()
    g_v0, g_aux0 = v_lg0.grad.detach().clone(), aux_lg0.grad.detach().clone()

    for t in (v_lg0, v_lg1, aux_lg0, aux_lg1):
        t.grad = None

    # Point-level reference
    flg0, flg1 = v_lg0[:, p2v0], v_lg1[:, p2v1]
    alg0, alg1 = aux_lg0[:, p2v0], aux_lg1[:, p2v1]
    ref_main, _ = hungarian_balanced_ce_loss(
        [flg0, flg1],
        [torch.softmax(flg0.detach(), dim=0), torch.softmax(flg1.detach(), dim=0)],
        pred.valid_masks,
        batch,
        min_points=10,
        dice_weight=0.5,
        point_ce_weight=0.8,
        unmatched_mass_weight=0.10,
    )
    ref_aux, _ = hungarian_balanced_ce_loss(
        [alg0, alg1],
        [torch.softmax(alg0.detach(), dim=0), torch.softmax(alg1.detach(), dim=0)],
        pred.valid_masks,
        batch,
        min_points=10,
        dice_weight=0.5,
        point_ce_weight=0.8,
        unmatched_mass_weight=0.10,
    )
    loss_ref = ref_main + 0.5 * ref_aux
    loss_ref.backward()

    assert torch.allclose(loss_vox.detach(), loss_ref.detach(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(g_v0, v_lg0.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(g_aux0, aux_lg0.grad, atol=1e-5, rtol=1e-5)
