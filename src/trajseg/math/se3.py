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

    # Compute weighted means & 3x3 cross-covariance in FP32 via matmul (avoids 1/64 FP64 penalty
    # on Ada/L4 GPUs and avoids materializing [K, N, 3] temporaries), then run tiny 3x3 SVD in FP64.
    p32 = p.to(torch.float32)
    q32 = q.to(torch.float32)
    w32 = weights.to(torch.float32).clamp_min(0.0)

    w_sum = w32.sum(dim=1, keepdim=True)  # [K, 1]
    valid_slot = w_sum.squeeze(-1) > min_weight  # [K]
    w_norm = w32 / w_sum.clamp_min(min_weight)  # [K, N]

    if p32.ndim == 2 and q32.ndim == 2:
        p_mean = w_norm @ p32  # [K, 3]
        q_mean = w_norm @ q32  # [K, 3]
        # Cross-covariance H = sum_i w_i (q_i - q_mean)(p_i - p_mean)^T = sum_i w_i q_i p_i^T - q_mean p_mean^T
        qp_flat = (q32.unsqueeze(2) * p32.unsqueeze(1)).reshape(-1, 9)  # [N, 9]
        cov = (w_norm @ qp_flat).view(num_slots, 3, 3) - q_mean.unsqueeze(2) * p_mean.unsqueeze(1)
    else:
        if p32.ndim == 2:
            p32 = p32.unsqueeze(0).expand(num_slots, -1, -1)
        if q32.ndim == 2:
            q32 = q32.unsqueeze(0).expand(num_slots, -1, -1)
        p_mean = torch.bmm(w_norm.unsqueeze(1), p32).squeeze(1)  # [K, 3]
        q_mean = torch.bmm(w_norm.unsqueeze(1), q32).squeeze(1)  # [K, 3]
        p_centered = p32 - p_mean.unsqueeze(1)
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

    # Build J = [-[p_tilde]_x, I_3] without materializing [K, N, 3, 6] via block algebra:
    # Let a = p_tilde [K, N, 3], r = residual [K, N, 3].
    # J_rot = -[a]_x => J_rot^T r = a x r, and J_rot^T J_rot = ||a||^2 I - a a^T
    # J_trans = I_3  => J_trans^T r = r,   and J_trans^T J_trans = I_3
    # J_rot^T J_trans = [a]_x
    a = p_tilde
    a_sq = (a * a).sum(dim=-1)  # [K, N]

    # Top-left 3x3 block: sum_i w_i (||a_i||^2 I - a_i a_i^T) using cuBLAS bmm
    eye3 = torch.eye(3, dtype=dtype, device=device).unsqueeze(0).expand(num_slots, 3, 3)
    w_a = w_norm.unsqueeze(-1) * a  # [K, N, 3]
    h_rr = (w_norm * a_sq).sum(dim=1).view(num_slots, 1, 1) * eye3 - torch.bmm(w_a.transpose(1, 2), a)
    # Top-right 3x3 block: sum_i w_i [a_i]_x = [sum_i w_i a_i]_x
    a_mean = w_a.sum(dim=1)  # [K, 3]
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
    g_rot = torch.linalg.cross(w_a, residual, dim=-1).sum(dim=1)
    g_trans = (w_norm.unsqueeze(-1) * residual).sum(dim=1)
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
