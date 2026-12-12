"""Batched SE(3) Lie group / Lie algebra operators and manifold optimization.

Provides numerically stable, vectorized rigid-body motion estimation on SE(3):
1. Weighted Kabsch-Umeyama closed-form initialization on SO(3) x R^3 (det(R) = +1).
2. Damped Levenberg-Marquardt / IRLS (Huber) refinement in the tangent space se(3),
   guaranteeing bounded condition numbers even for empty, collinear, or coplanar segments.
"""

from __future__ import annotations

import torch
from torch import Tensor


def hat(omega: Tensor) -> Tensor:
    """Map 3D rotation vector(s) `[..., 3]` to skew-symmetric matrix `[..., 3, 3]` in so(3)."""
    wx, wy, wz = omega.unbind(dim=-1)
    zeros = torch.zeros_like(wx)
    row0 = torch.stack([zeros, -wz, wy], dim=-1)
    row1 = torch.stack([wz, zeros, -wx], dim=-1)
    row2 = torch.stack([-wy, wx, zeros], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def so3_exp(omega: Tensor) -> Tensor:
    """Rodrigues exponential map from so(3) `[..., 3]` to SO(3) `[..., 3, 3]`.

    Uses 4th-order Taylor expansion for theta < 1e-2 rad (error < 1e-11, avoiding FP32
    cancellation in 1 - cos(theta)) and half-angle formula 2*sin^2(theta/2)/theta^2 outside.
    """
    theta_sq = (omega * omega).sum(dim=-1, keepdim=True).unsqueeze(-1)  # [..., 1, 1]
    small = theta_sq < 1e-4
    safe_theta_sq = torch.where(small, torch.ones_like(theta_sq), theta_sq)
    safe_theta = torch.sqrt(safe_theta_sq)

    a_exact = torch.sin(safe_theta) / safe_theta
    half_sin = torch.sin(0.5 * safe_theta)
    b_exact = (2.0 * half_sin * half_sin) / safe_theta_sq

    a_taylor = 1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0
    b_taylor = 0.5 - theta_sq / 24.0 + (theta_sq * theta_sq) / 720.0

    a_coeff = torch.where(small, a_taylor, a_exact)
    b_coeff = torch.where(small, b_taylor, b_exact)

    omega_hat = hat(omega)
    eye = torch.eye(3, dtype=omega.dtype, device=omega.device).expand_as(omega_hat)
    return eye + a_coeff * omega_hat + b_coeff * (omega_hat @ omega_hat)


def se3_exp(xi: Tensor) -> tuple[Tensor, Tensor]:
    """Exponential map from se(3) twist `xi = [omega, upsilon]` (`[..., 6]`) to `(R, t)`.

    Returns:
        rot: `[..., 3, 3]` rotation matrix in SO(3).
        trans: `[..., 3]` translation vector in R^3.
    """
    omega = xi[..., :3]
    upsilon = xi[..., 3:]

    theta_sq = (omega * omega).sum(dim=-1, keepdim=True).unsqueeze(-1)
    small = theta_sq < 1e-4
    safe_theta_sq = torch.where(small, torch.ones_like(theta_sq), theta_sq)
    safe_theta = torch.sqrt(safe_theta_sq)

    a_exact = torch.sin(safe_theta) / safe_theta
    half_sin = torch.sin(0.5 * safe_theta)
    b_exact = (2.0 * half_sin * half_sin) / safe_theta_sq
    c_exact = (safe_theta - torch.sin(safe_theta)) / (safe_theta_sq * safe_theta)

    a_taylor = 1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0
    b_taylor = 0.5 - theta_sq / 24.0 + (theta_sq * theta_sq) / 720.0
    c_taylor = (1.0 / 6.0) - theta_sq / 120.0 + (theta_sq * theta_sq) / 5040.0

    a_coeff = torch.where(small, a_taylor, a_exact)
    b_coeff = torch.where(small, b_taylor, b_exact)
    c_coeff = torch.where(small, c_taylor, c_exact)

    omega_hat = hat(omega)
    omega_hat_sq = omega_hat @ omega_hat
    eye = torch.eye(3, dtype=xi.dtype, device=xi.device).expand_as(omega_hat)

    rot = eye + a_coeff * omega_hat + b_coeff * omega_hat_sq
    v_mat = eye + b_coeff * omega_hat + c_coeff * omega_hat_sq
    trans = torch.einsum("...ij,...j->...i", v_mat, upsilon)
    return rot, trans


def apply_se3(rot: Tensor, trans: Tensor, points: Tensor) -> Tensor:
    """Apply batched rigid transforms `(rot [K, 3, 3], trans [K, 3])` to `points` (`[N, 3]` or `[K, N, 3]`)."""
    if points.ndim == 2:
        return torch.einsum("kij,nj->kni", rot, points) + trans.unsqueeze(1)
    return torch.einsum("kij,knj->kni", rot, points) + trans.unsqueeze(1)


def weighted_kabsch_se3(
    p: Tensor,
    q: Tensor,
    weights: Tensor,
    min_weight: float = 1e-4,
) -> tuple[Tensor, Tensor]:
    """Closed-form batched Weighted Kabsch rigid alignment on SE(3).

    Minimizes `sum_i w_{k,i} || R_k p_i + t_k - q_i ||_2^2` subject to `R_k in SO(3)`.

    Args:
        p: Source points `[N, 3]` or `[K, N, 3]`.
        q: Target points `[N, 3]` or `[K, N, 3]`.
        weights: Non-negative weights `[K, N]`.
        min_weight: Total weight below which the transform falls back to identity `(I, 0)`.

    Returns:
        rot: `[K, 3, 3]` proper rotation matrices in SO(3) (`det = +1`).
        trans: `[K, 3]` translation vectors.
    """
    orig_dtype = p.dtype
    device = p.device
    num_slots = weights.shape[0]

    # Compute two-pass centered 3x3 cross-covariance in FP32 via cuBLAS bmm:
    # - Avoids the 1/64 FP64 ALU penalty on Ada/L4 GPUs.
    # - Avoids catastrophic cancellation of one-pass E[qp^T] - E[q]E[p]^T for small objects at 50m.
    # - Runs the tiny [K, 3, 3] SVD in FP64 for rock-solid orthogonality and det(R) = +1.
    p32 = p.to(torch.float32)
    q32 = q.to(torch.float32)
    w32 = weights.to(torch.float32).clamp_min(0.0)

    w_sum = w32.sum(dim=1, keepdim=True)  # [K, 1]
    valid_slot = w_sum.squeeze(-1) > min_weight  # [K]
    w_norm = w32 / w_sum.clamp_min(min_weight)  # [K, N]

    if p32.ndim == 2:
        p_mean = w_norm @ p32  # [K, 3]
        p_centered = p32.unsqueeze(0) - p_mean.unsqueeze(1)  # [K, N, 3]
    else:
        p_mean = torch.bmm(w_norm.unsqueeze(1), p32).squeeze(1)  # [K, 3]
        p_centered = p32 - p_mean.unsqueeze(1)

    if q32.ndim == 2:
        q_mean = w_norm @ q32  # [K, 3]
        q_centered = q32.unsqueeze(0) - q_mean.unsqueeze(1)  # [K, N, 3]
    else:
        q_mean = torch.bmm(w_norm.unsqueeze(1), q32).squeeze(1)  # [K, 3]
        q_centered = q32 - q_mean.unsqueeze(1)

    cov = torch.bmm((w_norm.unsqueeze(-1) * q_centered).transpose(1, 2), p_centered)

    # Run 3x3 SVD in float64 (only K x 3 x 3 elements) for rock-solid orthogonality and det sign.
    cov64 = cov.to(torch.float64)
    p_mean64 = p_mean.to(torch.float64)
    q_mean64 = q_mean.to(torch.float64)

    # Guard against non-finite entries
    finite_cov = torch.isfinite(cov64).all(dim=(-2, -1))
    use_svd = valid_slot & finite_cov
    safe_cov = torch.where(
        use_svd.view(num_slots, 1, 1),
        cov64,
        torch.eye(3, dtype=torch.float64, device=device).expand(num_slots, 3, 3),
    )

    u_mat, _, vh_mat = torch.linalg.svd(safe_cov, full_matrices=True)
    det_sign = torch.linalg.det(u_mat @ vh_mat)
    # Enforce det(R) = +1 (SO(3), no reflections)
    diag = torch.ones((num_slots, 3), dtype=torch.float64, device=device)
    diag[:, 2] = torch.where(det_sign < 0, -1.0, 1.0)
    rot = u_mat @ (diag.unsqueeze(-1) * vh_mat)
    trans = q_mean64 - torch.einsum("kij,kj->ki", rot, p_mean64)

    # Fallback to pure translation / identity for empty or degenerate slots
    eye = torch.eye(3, dtype=torch.float64, device=device).expand(num_slots, 3, 3)
    zero_t = torch.zeros((num_slots, 3), dtype=torch.float64, device=device)
    rot = torch.where(use_svd.view(num_slots, 1, 1), rot, eye)
    trans = torch.where(use_svd.view(num_slots, 1), trans, zero_t)

    return rot.to(orig_dtype), trans.to(orig_dtype)


def huber_loss_from_norm(residual_norm: Tensor, delta: float) -> Tensor:
    """Smooth Huber penalty on Euclidean residual norms `r >= 0`."""
    quad = 0.5 * residual_norm * residual_norm
    lin = delta * (residual_norm - 0.5 * delta)
    return torch.where(residual_norm <= delta, quad, lin)


def _se3_gauss_newton_step(
    p: Tensor,
    q: Tensor,
    weights: Tensor,
    rot: Tensor,
    trans: Tensor,
    huber_delta: float,
    damping: float,
    min_weight: float,
    max_step_norm: float = 0.5,
) -> tuple[Tensor, Tensor]:
    """Single batched damped IRLS Gauss-Newton step on the SE(3) manifold.

    Uses left-perturbation Jacobian:
        d(Exp(delta_xi) * p_tilde) / d(delta_xi) |_{0} = [-[p_tilde]_x, I_3]
    Solving `(J^T W J + lambda I_6) delta_xi = -J^T W r` and retracting:
        R <- dR @ R,  t <- dR @ t + dt.
    """
    num_slots = weights.shape[0]
    device = p.device
    dtype = p.dtype

    p_tilde = apply_se3(rot, trans, p)  # [K, N, 3]
    q_exp = q.unsqueeze(0).expand_as(p_tilde) if q.ndim == 2 else q
    residual = p_tilde - q_exp  # [K, N, 3]

    # Huber IRLS weight: alpha = min(1, delta / ||r||)
    res_norm = torch.linalg.norm(residual, dim=-1).clamp_min(1e-8)  # [K, N]
    if huber_delta > 0:
        irls_w = torch.where(res_norm <= huber_delta, torch.ones_like(res_norm), huber_delta / res_norm)
    else:
        irls_w = torch.ones_like(res_norm)

    eff_w = weights.clamp_min(0.0) * irls_w  # [K, N]
    w_sum = eff_w.sum(dim=1).clamp_min(min_weight)  # [K]
    w_norm = eff_w / w_sum.unsqueeze(1)  # [K, N]

    # Center the left-perturbation at each slot's own weighted centroid a_mean = sum_i w_i a_i:
    # Let a_c = a - a_mean (so sum_i w_i a_c = 0). Then J = [-[a_c]_x, I_3] is EXACTLY
    # block-diagonal: H_rt = [sum_i w_i a_c]_x = 0!
    # Benefits:
    # 1. Eliminates 50m^2 lever-arm catastrophic cancellation in H_rr for distant small objects.
    # 2. Decouples rotation (well-conditioned 3x3 solve) from translation (closed-form division).
    # 3. Makes Levenberg-Marquardt damping isotropic and independent of distance from ego.
    a = p_tilde
    a_mean = (w_norm.unsqueeze(-1) * a).sum(dim=1)  # [K, 3]
    a_c = a - a_mean.unsqueeze(1)  # [K, N, 3]
    a_c_sq = (a_c * a_c).sum(dim=-1)  # [K, N]
    w_ac = w_norm.unsqueeze(-1) * a_c  # [K, N, 3]

    eye3 = torch.eye(3, dtype=dtype, device=device).unsqueeze(0).expand(num_slots, 3, 3)
    h_rr = (w_norm * a_c_sq).sum(dim=1).view(num_slots, 1, 1) * eye3 - torch.bmm(
        w_ac.transpose(1, 2), a_c
    )
    h_rr_damped = h_rr + damping * eye3

    g_rot = torch.linalg.cross(w_ac, residual, dim=-1).sum(dim=1)  # [K, 3]
    g_trans = (w_norm.unsqueeze(-1) * residual).sum(dim=1)  # [K, 3]

    # Solve 3x3 rotation system in float64; translation block is scalar diagonal (sum(w_norm) + lambda) I_3.
    delta_omega = torch.linalg.solve(
        h_rr_damped.to(torch.float64), -g_rot.to(torch.float64)
    ).to(dtype)
    w_norm_sum = w_norm.sum(dim=1, keepdim=True)  # [K, 1]
    delta_t_local = -g_trans / (w_norm_sum + damping)  # [K, 3]

    # Zero out updates for empty slots and clamp rotation step norm for trust-region stability
    active = (eff_w.sum(dim=1) > min_weight).unsqueeze(-1)
    delta_omega = torch.where(
        active & torch.isfinite(delta_omega), delta_omega, torch.zeros_like(delta_omega)
    )
    delta_t_local = torch.where(
        active & torch.isfinite(delta_t_local), delta_t_local, torch.zeros_like(delta_t_local)
    )

    rot_step_norm = torch.linalg.norm(delta_omega, dim=-1, keepdim=True)
    rot_scale = torch.clamp(max_step_norm / rot_step_norm.clamp_min(1e-8), max=1.0)
    delta_omega = delta_omega * rot_scale

    # Exact SE(3) retraction around centroid a_mean:
    # a' = dR (a - a_mean) + a_mean + delta_t_local => R_new = dR R, t_new = dR (t - a_mean) + a_mean + delta_t_local
    d_rot = so3_exp(delta_omega)
    new_rot = d_rot @ rot
    new_trans = torch.einsum("kij,kj->ki", d_rot, trans - a_mean) + a_mean + delta_t_local
    return new_rot, new_trans


def optimize_se3_irls(
    p: Tensor,
    q: Tensor,
    weights: Tensor,
    num_iters: int = 3,
    huber_delta: float = 0.08,
    damping: float = 1e-3,
    min_weight: float = 1e-4,
    differentiable_last_step: bool = False,
) -> tuple[Tensor, Tensor]:
    """Optimize per-slot rigid transforms `(R_k, t_k) in SE(3)` via Kabsch + IRLS Gauss-Newton.

    Args:
        p: Source points `[N, 3]` or `[K, N, 3]` in meters.
        q: Target points `p + flow` `[N, 3]` or `[K, N, 3]` in meters.
        weights: Non-negative soft assignment weights `[K, N]`.
        num_iters: Number of damped Gauss-Newton / IRLS refinement steps on se(3).
        huber_delta: Huber threshold in meters (`<= 0` reduces to weighted L2).
        damping: Levenberg-Marquardt damping `lambda` on `H + lambda I_6`.
        min_weight: Minimum effective weight sum for a slot to be considered active.
        differentiable_last_step: If `True`, backpropagate through the final damped GN step
            (useful if jointly optimizing flow predictions). If `False` (default), returns
            detached optimal `(R*, t*)` leveraging the Envelope Theorem on SE(3).

    Returns:
        rot: `[K, 3, 3]` rotation matrices in SO(3).
        trans: `[K, 3]` translation vectors.
    """
    with torch.no_grad():
        rot, trans = weighted_kabsch_se3(p, q, weights, min_weight=min_weight)
        no_grad_iters = max(0, num_iters - (1 if differentiable_last_step else 0))
        for _ in range(no_grad_iters):
            rot, trans = _se3_gauss_newton_step(
                p=p,
                q=q,
                weights=weights,
                rot=rot,
                trans=trans,
                huber_delta=huber_delta,
                damping=damping,
                min_weight=min_weight,
            )

    if differentiable_last_step and num_iters > 0:
        rot, trans = _se3_gauss_newton_step(
            p=p,
            q=q,
            weights=weights,
            rot=rot,
            trans=trans,
            huber_delta=huber_delta,
            damping=damping,
            min_weight=min_weight,
        )

    return rot, trans


def optimize_se3_l2_batched(
    pts_list: list[Tensor],
    tgt_list: list[Tensor],
    weights_list: list[Tensor],
    *,
    damping: float = 1e-3,
    min_weight: float = 1e-4,
    differentiable_gn_step: bool = True,
    max_step_norm: float = 0.5,
) -> tuple[list[Tensor], list[Tensor]]:
    """Batched pure-L2 SE(3) Kabsch + optional 1-step differentiable damped Gauss-Newton.

    Consolidates cuSOLVER `svd` and `solve` across all `B` variable-length frames into one
    `[sum_b K_b, 3, 3]` batched call each (eliminating serial per-sample launch bubbles while
    avoiding zero-padding point FLOPs and SVD backward NaNs).
    """
    if not pts_list:
        return [], []

    device = pts_list[0].device
    orig_dtype = pts_list[0].dtype
    slot_counts = [int(w.shape[0]) for w in weights_list]
    total_slots = sum(slot_counts)
    if total_slots == 0:
        return (
            [torch.empty((0, 3, 3), dtype=orig_dtype, device=device) for _ in pts_list],
            [torch.empty((0, 3), dtype=orig_dtype, device=device) for _ in pts_list],
        )

    # 1. Per-sample two-pass centered cross-covariances -> ONE batched [B*K, 3, 3] FP64 SVD.
    with torch.no_grad():
        cov_list: list[Tensor] = []
        p_mean_list: list[Tensor] = []
        q_mean_list: list[Tensor] = []
        valid_list: list[Tensor] = []

        for p, q, w in zip(pts_list, tgt_list, weights_list, strict=True):
            k_b = int(w.shape[0])
            if k_b == 0:
                continue
            p32 = p.to(torch.float32)
            q32 = q.to(torch.float32)
            w32 = w.to(torch.float32).clamp_min(0.0)
            w_sum = w32.sum(dim=1, keepdim=True)
            valid_slot = w_sum.squeeze(-1) > min_weight
            w_norm = w32 / w_sum.clamp_min(min_weight)

            p_mean = w_norm @ p32
            q_mean = w_norm @ q32
            p_c = p32.unsqueeze(0) - p_mean.unsqueeze(1)
            q_c = q32.unsqueeze(0) - q_mean.unsqueeze(1)
            cov = torch.bmm((w_norm.unsqueeze(-1) * q_c).transpose(1, 2), p_c)

            cov_list.append(cov)
            p_mean_list.append(p_mean)
            q_mean_list.append(q_mean)
            valid_list.append(valid_slot)

        cov64 = torch.cat(cov_list, dim=0).to(torch.float64)
        p_mean64 = torch.cat(p_mean_list, dim=0).to(torch.float64)
        q_mean64 = torch.cat(q_mean_list, dim=0).to(torch.float64)
        valid_all = torch.cat(valid_list, dim=0)

        finite_cov = torch.isfinite(cov64).all(dim=(-2, -1))
        use_svd = valid_all & finite_cov
        eye64 = torch.eye(3, dtype=torch.float64, device=device).expand(total_slots, 3, 3)
        safe_cov = torch.where(use_svd.view(total_slots, 1, 1), cov64, eye64)

        u_mat, _, vh_mat = torch.linalg.svd(safe_cov, full_matrices=True)
        det_sign = torch.linalg.det(u_mat @ vh_mat)
        diag = torch.ones((total_slots, 3), dtype=torch.float64, device=device)
        diag[:, 2] = torch.where(det_sign < 0, -1.0, 1.0)
        rot_all = u_mat @ (diag.unsqueeze(-1) * vh_mat)
        trans_all = q_mean64 - torch.einsum("kij,kj->ki", rot_all, p_mean64)

        zero_t64 = torch.zeros((total_slots, 3), dtype=torch.float64, device=device)
        rot_all = torch.where(use_svd.view(total_slots, 1, 1), rot_all, eye64).to(torch.float32)
        trans_all = torch.where(use_svd.view(total_slots, 1), trans_all, zero_t64).to(torch.float32)

    rot_init_list = list(torch.split(rot_all, slot_counts, dim=0))
    trans_init_list = list(torch.split(trans_all, slot_counts, dim=0))

    if not differentiable_gn_step:
        return (
            [r.to(orig_dtype) for r in rot_init_list],
            [t.to(orig_dtype) for t in trans_init_list],
        )

    # 2. Single batched differentiable damped L2 Gauss-Newton step (exact implicit diff at Kabsch optimum).
    h_rr_list: list[Tensor] = []
    g_rot_list: list[Tensor] = []
    g_trans_list: list[Tensor] = []
    a_mean_list: list[Tensor] = []
    w_norm_sum_list: list[Tensor] = []
    active_list: list[Tensor] = []
    eye3 = torch.eye(3, dtype=torch.float32, device=device)

    for p, q, w, rot_b, trans_b in zip(
        pts_list, tgt_list, weights_list, rot_init_list, trans_init_list, strict=True
    ):
        k_b = int(w.shape[0])
        if k_b == 0:
            continue
        p32 = p.to(torch.float32)
        q32 = q.to(torch.float32)
        eff_w = w.to(torch.float32).clamp_min(0.0)
        w_sum_raw = eff_w.sum(dim=1)
        w_norm = eff_w / w_sum_raw.clamp_min(min_weight).unsqueeze(1)

        p_tilde = apply_se3(rot_b, trans_b, p32)  # [K_b, N_b, 3]
        residual = p_tilde - q32.unsqueeze(0)

        a_mean = (w_norm.unsqueeze(-1) * p_tilde).sum(dim=1)
        a_c = p_tilde - a_mean.unsqueeze(1)
        a_c_sq = (a_c * a_c).sum(dim=-1)
        w_ac = w_norm.unsqueeze(-1) * a_c

        h_rr = (w_norm * a_c_sq).sum(dim=1).view(k_b, 1, 1) * eye3.unsqueeze(0) - torch.bmm(
            w_ac.transpose(1, 2), a_c
        )
        g_rot = torch.linalg.cross(w_ac, residual, dim=-1).sum(dim=1)
        g_trans = (w_norm.unsqueeze(-1) * residual).sum(dim=1)

        h_rr_list.append(h_rr)
        g_rot_list.append(g_rot)
        g_trans_list.append(g_trans)
        a_mean_list.append(a_mean)
        w_norm_sum_list.append(w_norm.sum(dim=1, keepdim=True))
        active_list.append((w_sum_raw > min_weight).unsqueeze(-1))

    h_rr_all = torch.cat(h_rr_list, dim=0) + damping * eye3.unsqueeze(0)
    g_rot_all = torch.cat(g_rot_list, dim=0)
    g_trans_all = torch.cat(g_trans_list, dim=0)
    a_mean_all = torch.cat(a_mean_list, dim=0)
    w_norm_sum_all = torch.cat(w_norm_sum_list, dim=0)
    active_all = torch.cat(active_list, dim=0)

    delta_omega = torch.linalg.solve(
        h_rr_all.to(torch.float64), -g_rot_all.to(torch.float64)
    ).to(torch.float32)
    delta_t_local = -g_trans_all / (w_norm_sum_all + damping)

    delta_omega = torch.where(
        active_all & torch.isfinite(delta_omega), delta_omega, torch.zeros_like(delta_omega)
    )
    delta_t_local = torch.where(
        active_all & torch.isfinite(delta_t_local), delta_t_local, torch.zeros_like(delta_t_local)
    )

    rot_step_norm = torch.linalg.norm(delta_omega, dim=-1, keepdim=True)
    rot_scale = torch.clamp(max_step_norm / rot_step_norm.clamp_min(1e-8), max=1.0)
    delta_omega = delta_omega * rot_scale

    d_rot = so3_exp(delta_omega)
    new_rot_all = (d_rot @ rot_all).to(orig_dtype)
    new_trans_all = (
        torch.einsum("kij,kj->ki", d_rot, trans_all - a_mean_all) + a_mean_all + delta_t_local
    ).to(orig_dtype)

    return (
        list(torch.split(new_rot_all, slot_counts, dim=0)),
        list(torch.split(new_trans_all, slot_counts, dim=0)),
    )
