"""Mathematical and numerical stability tests for SE(3) manifold optimization."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from trajseg.math import (
    apply_se3,
    optimize_se3_irls,
    optimize_se3_l2_batched,
    se3_exp,
    so3_exp,
    weighted_kabsch_se3,
)
from trajseg.modeling import FlowSmoothLoss


def test_so3_and_se3_exp_orthogonality_and_small_angles() -> None:
    xi = torch.tensor(
        [
            [0.0, 0.0, 0.0, 1.0, -2.0, 3.0],
            [1e-9, -1e-9, 2e-9, 0.5, 0.2, -0.1],
            [0.3, -0.4, 0.8, 1.2, -0.5, 0.7],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    rot, trans = se3_exp(xi)
    assert torch.isfinite(rot).all() and torch.isfinite(trans).all()

    eye = torch.eye(3).expand_as(rot)
    assert torch.allclose(rot @ rot.transpose(-1, -2), eye, atol=1e-5)
    assert torch.allclose(torch.linalg.det(rot), torch.ones(3), atol=1e-5)

    # Verify smooth finite gradients at theta = 0
    (rot.sum() + trans.sum()).backward()
    assert xi.grad is not None and torch.isfinite(xi.grad).all()


def test_weighted_kabsch_and_irls_exact_recovery_with_outliers() -> None:
    torch.manual_seed(0)
    n_pts = 120
    pts = torch.randn(n_pts, 3) * 5.0

    r_gt0 = so3_exp(torch.tensor([0.05, -0.02, 0.35]))
    t_gt0 = torch.tensor([1.5, -0.8, 0.2])
    q0 = pts @ r_gt0.T + t_gt0

    r_gt1 = so3_exp(torch.tensor([-0.1, 0.08, -0.25]))
    t_gt1 = torch.tensor([-2.0, 1.1, -0.3])
    q1 = pts @ r_gt1.T + t_gt1

    # Add gross outliers to 10% of slot 0 points
    q0_noisy = q0.clone()
    q0_noisy[:12] += 10.0

    q_batched = torch.stack([q0_noisy, q1], dim=0)
    weights = torch.ones(2, n_pts)

    r_k, t_k = weighted_kabsch_se3(pts, q_batched, weights)
    assert torch.allclose(torch.linalg.det(r_k), torch.ones(2), atol=1e-5)
    assert torch.allclose(r_k[1], r_gt1, atol=1e-4)
    assert torch.allclose(t_k[1], t_gt1, atol=1e-4)

    # IRLS should recover slot 0 accurately despite 10% gross outliers
    r_irls, t_irls = optimize_se3_irls(pts, q_batched, weights, num_iters=6, huber_delta=0.05)
    assert torch.allclose(r_irls[0], r_gt0, atol=2e-2)
    assert torch.allclose(t_irls[0], t_gt0, atol=5e-2)

    # Distant small object (0.2m pedestrian at 50m) must not suffer lever-arm cancellation in Kabsch or IRLS GN
    small_obj = torch.randn(60, 3) * 0.15 + torch.tensor([50.0, -45.0, 0.5])
    r_ped = so3_exp(torch.tensor([0.02, -0.03, 0.25]))
    t_ped = torch.tensor([0.4, -0.3, 0.05])
    q_ped = small_obj @ r_ped.T + t_ped
    r_est, t_est = weighted_kabsch_se3(small_obj, q_ped, torch.ones(1, 60))
    assert torch.allclose(r_est[0], r_ped, atol=1e-4)
    assert torch.allclose(t_est[0], t_ped, atol=1e-3)

    # Also verify centroid-centered IRLS Gauss-Newton recovers the exact pose at 50m despite 10% gross outliers
    q_ped_noisy = q_ped.clone()
    q_ped_noisy[:6] += 4.0
    r_ped_irls, t_ped_irls = optimize_se3_irls(
        small_obj, q_ped_noisy, torch.ones(1, 60), num_iters=6, huber_delta=0.05, damping=1e-4
    )
    assert torch.allclose(r_ped_irls[0], r_ped, atol=2e-2)
    # Check transformed inlier residual (more direct than global t at 50m lever arm)
    inlier_err = torch.linalg.norm((small_obj[6:] @ r_ped_irls[0].T + t_ped_irls[0]) - q_ped[6:], dim=-1).mean()
    assert inlier_err.item() < 1e-2


def test_se3_manifold_rejects_degenerate_and_zero_weight_nans() -> None:
    # Degenerate geometries: empty slot, 1-point slot, collinear points, coplanar points, mirrored reflection
    pts = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    # Mirrored target (improper reflection det = -1)
    q = pts.clone()
    q[:, 0] = -q[:, 0]

    weights = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # empty slot
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # single point
            [1.0, 1.0, 1.0, 1.0, 0.0, 0.0],  # strictly collinear
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # strictly coplanar + mirrored target
        ],
        dtype=torch.float32,
    )

    rot, trans = optimize_se3_irls(pts, q, weights, num_iters=4, damping=1e-3)
    assert torch.isfinite(rot).all() and torch.isfinite(trans).all()
    assert torch.allclose(torch.linalg.det(rot), torch.ones(4), atol=1e-4)
    eye = torch.eye(3).expand_as(rot)
    assert torch.allclose(rot @ rot.transpose(-1, -2), eye, atol=1e-4)


def test_flow_smooth_loss_prefers_splitting_rigid_bodies_and_stable_grad() -> None:
    torch.manual_seed(7)
    # Static ground + moving rigid car
    bg = torch.randn(100, 3) * torch.tensor([8.0, 8.0, 0.05])
    bg_flow = torch.zeros_like(bg)

    car = torch.randn(60, 3) * torch.tensor([1.5, 0.8, 0.5]) + torch.tensor([5.0, 2.0, 0.8])
    r_car = so3_exp(torch.tensor([0.0, 0.0, 0.2]))
    t_car = torch.tensor([1.2, 0.4, 0.0])
    car_flow = apply_se3(r_car.unsqueeze(0), t_car.unsqueeze(0), car)[0] - car

    pts = torch.cat([bg, car], dim=0)
    flow = torch.cat([bg_flow, car_flow], dim=0)

    loss_fn = FlowSmoothLoss(downsample_ratio=1)

    # Case 1: Correct 2-slot rigid segmentation
    good_logits = torch.full((4, pts.shape[0]), -30.0)
    good_logits[0, :100] = 30.0
    good_logits[1, 100:] = 30.0
    good_logits.requires_grad_(True)
    good_loss = loss_fn([pts], [F.softmax(good_logits, dim=0)], [flow])

    # Case 2: Collapsed single slot (all points in slot 0)
    bad_logits = torch.full((4, pts.shape[0]), -30.0)
    bad_logits[0, :] = 30.0
    bad_logits.requires_grad_(True)
    bad_loss = loss_fn([pts], [F.softmax(bad_logits, dim=0)], [flow])

    assert good_loss.item() < bad_loss.item() * 0.2

    # Check finite gradients even with extreme +/-30 logits (softmax underflows to exact 0.0!)
    good_loss.backward()
    bad_loss.backward()
    assert good_logits.grad is not None and torch.isfinite(good_logits.grad).all()
    assert bad_logits.grad is not None and torch.isfinite(bad_logits.grad).all()

    # Pure static scene (zero flow everywhere) must also remain finite and small
    zero_flow = torch.zeros_like(pts)
    static_logits = torch.randn(4, pts.shape[0], requires_grad=True)
    static_loss = loss_fn([pts], [F.softmax(static_logits, dim=0)], [zero_flow])
    static_loss.backward()
    assert torch.isfinite(static_loss) and torch.isfinite(static_logits.grad).all()


def test_se3_exp_fp32_small_angle_matches_fp64_forward_and_grad() -> None:
    """Regression (#16): theta = 2e-4 rad in FP32 must match FP64 translation and gradient."""
    for theta in (0.0, 1e-5, 2e-4, 5e-3, 1e-2, 2e-2):
        xi32 = torch.tensor([0.0, 0.0, theta, 1.0, 0.0, 0.0], dtype=torch.float32, requires_grad=True)
        xi64 = torch.tensor([0.0, 0.0, theta, 1.0, 0.0, 0.0], dtype=torch.float64, requires_grad=True)

        r32, t32 = se3_exp(xi32)
        r64, t64 = se3_exp(xi64)
        assert torch.allclose(r32.double(), r64, atol=1e-6)
        assert torch.allclose(t32.double(), t64, atol=1e-6)

        t32[1].backward()
        t64[1].backward()
        assert xi32.grad is not None and xi64.grad is not None
        assert torch.allclose(xi32.grad.double(), xi64.grad, atol=1e-4)


def test_flow_smooth_loss_filters_nonfinite_flows() -> None:
    """Regression (#4): single or all NaN flow points must not poison loss or gradients."""
    torch.manual_seed(3)
    pts = torch.randn(100, 3) * 4.0
    flow = torch.ones_like(pts) * 0.3
    flow[17, 1] = float("nan")
    flow[42, 0] = float("inf")

    logits = torch.randn(4, pts.shape[0], requires_grad=True)
    loss_fn = FlowSmoothLoss(downsample_ratio=1)
    loss = loss_fn([pts], [F.softmax(logits, dim=0)], [flow])
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    # All-NaN flow must also yield finite zero loss & finite zero gradients
    all_nan = torch.full_like(flow, float("nan"))
    logits2 = torch.randn(4, pts.shape[0], requires_grad=True)
    loss2 = loss_fn([pts], [F.softmax(logits2, dim=0)], [all_nan])
    assert torch.isfinite(loss2)
    loss2.backward()
    assert logits2.grad is not None and torch.isfinite(logits2.grad).all()


def test_optimize_se3_l2_batched_matches_single_sample_and_backprops() -> None:
    """Batched [B*K] pure-L2 SE(3) matches per-sample Kabsch+GN and produces finite gradients."""
    torch.manual_seed(19)
    pts_list = [torch.randn(180, 3), torch.randn(240, 3)]
    r_true = so3_exp(torch.tensor([[0.15, -0.1, 0.25], [-0.2, 0.08, 0.12]]))
    t_true = torch.tensor([[0.7, -0.3, 0.1], [-0.5, 0.6, 0.05]])
    tgt_list = [
        apply_se3(r_true[b : b + 1], t_true[b : b + 1], pts_list[b])[0]
        for b in range(2)
    ]
    w_list = [F.softmax(torch.randn(4, p.shape[0]), dim=0).requires_grad_(True) for p in pts_list]

    rot_b, trans_b = optimize_se3_l2_batched(
        pts_list, tgt_list, w_list, damping=1e-3, differentiable_gn_step=True
    )
    for b in range(2):
        r_ref, t_ref = optimize_se3_irls(
            pts_list[b],
            tgt_list[b],
            w_list[b].detach(),
            num_iters=1,
            huber_delta=0.0,
            damping=1e-3,
            differentiable_last_step=False,
        )
        assert torch.allclose(rot_b[b], r_ref, atol=1e-4)
        assert torch.allclose(trans_b[b], t_ref, atol=1e-4)

    # Verify gradients through differentiable batched GN step are finite
    loss = sum(
        (apply_se3(rot_b[b], trans_b[b], pts_list[b]) - tgt_list[b].unsqueeze(0)).pow(2).mean()
        for b in range(2)
    )
    loss.backward()
    for w in w_list:
        assert w.grad is not None and torch.isfinite(w.grad).all()


def test_flow_smooth_loss_l2_kabsch_filters_outliers_and_separates_rigid_bodies() -> None:
    """EXP004 unit test: pure L2 Kabsch cleanly separates rigid motion and ignores >max_flow_norm spikes."""
    torch.manual_seed(23)
    bg = torch.randn(400, 3) * torch.tensor([15.0, 15.0, 0.5])
    car = torch.randn(40, 3) * torch.tensor([1.0, 0.6, 0.5]) + torch.tensor([8.0, 2.0, 0.8])
    pts = torch.cat([bg, car], dim=0)
    flow = torch.cat([torch.zeros_like(bg), torch.tensor([0.8, 0.0, 0.0]).expand_as(car)], dim=0)
    # Inject an extreme 12m outlier spike that must be excluded by max_flow_norm=4.0
    flow[0] = torch.tensor([12.0, 0.0, 0.0])

    for composite in (False, True):
        loss_fn = FlowSmoothLoss(
            max_flow_norm=4.0,
            composite_residual=composite,
            differentiable_gn_step=True,
        )
        clean_logits = torch.full((4, pts.shape[0]), -20.0)
        clean_logits[0, :400] = 20.0
        clean_logits[1, 400:] = 20.0
        l_clean = loss_fn([pts], [F.softmax(clean_logits, dim=0)], [flow])

        merged_logits = torch.full((4, pts.shape[0]), -20.0)
        merged_logits[0, :] = 20.0
        l_merged = loss_fn([pts], [F.softmax(merged_logits, dim=0)], [flow])

        assert l_clean.item() < 1e-4
        assert l_merged.item() > 0.04

        soft_logits = torch.randn(4, pts.shape[0], requires_grad=True)
        l_soft = loss_fn([pts], [F.softmax(soft_logits, dim=0)], [flow])
        assert torch.isfinite(l_soft)
        l_soft.backward()
        assert soft_logits.grad is not None and torch.isfinite(soft_logits.grad).all()
