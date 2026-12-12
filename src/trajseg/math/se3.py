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

    Uses 4th-order Taylor expansion near theta = 0 to avoid 0/0 singularities.
    """
    theta_sq = (omega * omega).sum(dim=-1, keepdim=True).unsqueeze(-1)  # [..., 1, 1]
    theta = torch.sqrt(theta_sq.clamp_min(1e-16))
    small = theta_sq < 1e-8

    a_exact = torch.sin(theta) / theta
    b_exact = (1.0 - torch.cos(theta)) / theta_sq.clamp_min(1e-16)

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
    theta = torch.sqrt(theta_sq.clamp_min(1e-16))
    small = theta_sq < 1e-8

    a_exact = torch.sin(theta) / theta
    b_exact = (1.0 - torch.cos(theta)) / theta_sq.clamp_min(1e-16)
    c_exact = (theta - torch.sin(theta)) / (theta_sq * theta).clamp_min(1e-24)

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

    # Run 3x3 SVD in float64 for rock-solid orthogonality and determinant sign.
    p64 = p.to(torch.float64)
    q64 = q.to(torch.float64)
    w64 = weights.to(torch.float64).clamp_min(0.0)

    if p64.ndim == 2:
        p64 = p64.unsqueeze(0).expand(num_slots, -1, -1)
    if q64.ndim == 2:
        q64 = q64.unsqueeze(0).expand(num_slots, -1, -1)

    w_sum = w64.sum(dim=1, keepdim=True)  # [K, 1]
    valid_slot = w_sum.squeeze(-1) > min_weight  # [K]
    w_norm = w64 / w_sum.clamp_min(min_weight)  # [K, N]

    p_mean = torch.einsum("kn,kni->ki", w_norm, p64)  # [K, 3]
    q_mean = torch.einsum("kn,kni->ki", w_norm, q64)  # [K, 3]

    p_centered = p64 - p_mean.unsqueeze(1)  # [K, N, 3]
    q_centered = q64 - q_mean.unsqueeze(1)  # [K, N, 3]

    # Cross-covariance H = sum_i w_i * q_centered_i * p_centered_i^T  -> [K, 3, 3]
    cov = torch.einsum("kn,kni,knj->kij", w_norm, q_centered, p_centered)

    # Guard against non-finite entries
    finite_cov = torch.isfinite(cov).all(dim=(-2, -1))
    use_svd = valid_slot & finite_cov
    safe_cov = torch.where(
        use_svd.view(num_slots, 1, 1),
        cov,
        torch.eye(3, dtype=torch.float64, device=device).expand(num_slots, 3, 3),
    )

    u_mat, _, vh_mat = torch.linalg.svd(safe_cov, full_matrices=True)
    det_sign = torch.linalg.det(u_mat @ vh_mat)
    # Enforce det(R) = +1 (SO(3), no reflections)
    diag = torch.ones((num_slots, 3), dtype=torch.float64, device=device)
    diag[:, 2] = torch.where(det_sign < 0, -1.0, 1.0)
    rot = u_mat @ (diag.unsqueeze(-1) * vh_mat)
    trans = q_mean - torch.einsum("kij,kj->ki", rot, p_mean)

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

    # Build J = [-[p_tilde]_x, I_3] without materializing [K, N, 3, 6] via block algebra:
    # Let a = p_tilde [K, N, 3], r = residual [K, N, 3].
    # J_rot = -[a]_x => J_rot^T r = a x r, and J_rot^T J_rot = ||a||^2 I - a a^T
    # J_trans = I_3  => J_trans^T r = r,   and J_trans^T J_trans = I_3
    # J_rot^T J_trans = [a]_x
    a = p_tilde
    a_sq = (a * a).sum(dim=-1)  # [K, N]

    # Top-left 3x3 block: sum_i w_i (||a_i||^2 I - a_i a_i^T)
    eye3 = torch.eye(3, dtype=dtype, device=device).unsqueeze(0).expand(num_slots, 3, 3)
    h_rr = (w_norm * a_sq).sum(dim=1).view(num_slots, 1, 1) * eye3 - torch.einsum(
        "kn,kni,knj->kij", w_norm, a, a
    )
    # Top-right 3x3 block: sum_i w_i [a_i]_x = [sum_i w_i a_i]_x
    a_mean = torch.einsum("kn,kni->ki", w_norm, a)  # [K, 3]
    h_rt = hat(a_mean)  # [K, 3, 3]
    # Bottom-right 3x3 block: (sum_i w_i) I_3
    w_norm_sum = w_norm.sum(dim=1).view(num_slots, 1, 1)
    h_tt = w_norm_sum * eye3

    h_top = torch.cat([h_rr, h_rt], dim=-1)  # [K, 3, 6]
    h_bot = torch.cat([h_rt.transpose(-1, -2), h_tt], dim=-1)  # [K, 3, 6]
    hessian = torch.cat([h_top, h_bot], dim=-2)  # [K, 6, 6]

    # Levenberg-Marquardt damping guarantees SPD linear system even for 0/1/collinear/coplanar points
    eye6 = torch.eye(6, dtype=dtype, device=device).unsqueeze(0).expand(num_slots, 6, 6)
    hessian = hessian + damping * eye6

    # Gradient g = sum_i w_i J_i^T r_i = [sum_i w_i (a_i x r_i), sum_i w_i r_i]
    g_rot = torch.einsum("kn,kni->ki", w_norm, torch.linalg.cross(a, residual, dim=-1))
    g_trans = torch.einsum("kn,kni->ki", w_norm, residual)
    grad = torch.cat([g_rot, g_trans], dim=-1)  # [K, 6]

    # Solve H * delta_xi = -g in float64 for clean conditioning
    delta_xi = torch.linalg.solve(hessian.to(torch.float64), -grad.to(torch.float64)).to(dtype)

    # Zero out updates for empty slots and clamp step norm for trust-region stability
    active = (eff_w.sum(dim=1) > min_weight).unsqueeze(-1)
    delta_xi = torch.where(active & torch.isfinite(delta_xi), delta_xi, torch.zeros_like(delta_xi))

    rot_step_norm = torch.linalg.norm(delta_xi[:, :3], dim=-1, keepdim=True)
    rot_scale = torch.clamp(max_step_norm / rot_step_norm.clamp_min(1e-8), max=1.0)
    delta_xi = torch.cat([delta_xi[:, :3] * rot_scale, delta_xi[:, 3:]], dim=-1)

    d_rot, d_trans = se3_exp(delta_xi)
    new_rot = d_rot @ rot
    new_trans = torch.einsum("kij,kj->ki", d_rot, trans) + d_trans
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
