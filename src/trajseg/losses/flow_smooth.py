"""SE(3) rigid-body manifold optimization loss for self-supervised 3D instance segmentation."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
from torch import Tensor

from trajseg.geometry.se3 import apply_se3, huber_loss_from_norm, optimize_se3_irls


class FlowSmoothLoss(nn.Module):
    """SE(3) manifold flow smoothness loss with robust ego-motion weighting and anti-collapse.

    Replaces unconstrained 12-DoF 4x4 affine `lstsq` with vectorized 6-DoF rigid-body
    optimization `(R_k, t_k) in SE(3)` per segment slot:

    1. Estimates scene ego-motion `T_ego in SE(3)` via Huber IRLS so moving foreground
       objects do not corrupt background estimation.
    2. Computes physics-grounded foreground importance weights from metric ego residuals
       (eliminating `quantile(0.6)` hard truncation and `normalize_flow` geometric distortion).
    3. Solves all K segment transforms `(R_k*, t_k*) in SE(3)` simultaneously via batched
       Weighted Kabsch + damped Levenberg-Marquardt on se(3), immune to rank deficiency
       and `sqrt(0)` gradient singularities.
    4. Evaluates Huber rigid-alignment residuals using the Envelope Theorem on SE(3)
       (or optional differentiable GN step) plus a hinged marginal slot-entropy regularizer
       to prevent trivial one-slot collapse.
    """

    def __init__(
        self,
        downsample_ratio: int = 4,
        irls_iters: int = 3,
        huber_delta: float = 0.08,
        damping: float = 1e-3,
        ego_irls_iters: int = 4,
        ego_motion_threshold: float = 0.05,
        background_sample_weight: float = 0.15,
        foreground_boost: float = 4.0,
        slot_entropy_weight: float = 0.02,
        min_effective_slots: float = 2.0,
        differentiable_gn_step: bool = False,
    ) -> None:
        super().__init__()
        self.downsample_ratio = max(1, int(downsample_ratio))
        self.irls_iters = max(1, int(irls_iters))
        self.huber_delta = float(huber_delta)
        self.damping = float(damping)
        self.ego_irls_iters = max(1, int(ego_irls_iters))
        self.ego_motion_threshold = float(ego_motion_threshold)
        self.background_sample_weight = float(background_sample_weight)
        self.foreground_boost = float(foreground_boost)
        self.slot_entropy_weight = float(slot_entropy_weight)
        self.min_effective_slots = float(min_effective_slots)
        self.differentiable_gn_step = bool(differentiable_gn_step)

    @torch.no_grad()
    def estimate_ego_residual(self, pts: Tensor, flow: Tensor) -> Tensor:
        """Estimate per-point ego-compensated motion magnitude (meters) via SE(3) Huber IRLS."""
        device = pts.device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            pts32 = pts.float()
            target32 = pts32 + flow.float()
            n_pts = pts32.shape[0]
            if n_pts < 4:
                return torch.linalg.norm(flow.float(), dim=-1)
            fit_pts = pts32[:: self.downsample_ratio] if n_pts > self.downsample_ratio * 4 else pts32
            fit_tgt = target32[:: self.downsample_ratio] if n_pts > self.downsample_ratio * 4 else target32
            uniform_w = torch.ones((1, fit_pts.shape[0]), dtype=torch.float32, device=device)
            r_ego, t_ego = optimize_se3_irls(
                p=fit_pts,
                q=fit_tgt,
                weights=uniform_w,
                num_iters=self.ego_irls_iters,
                huber_delta=self.ego_motion_threshold,
                damping=self.damping,
                differentiable_last_step=False,
            )
            ego_pred = apply_se3(r_ego, t_ego, pts32)[0]
            return torch.linalg.norm(ego_pred - target32, dim=-1)

    def _compute_point_importance(self, pts: Tensor, target_pts: Tensor) -> Tensor:
        """Estimate ego-motion on SE(3) and assign smooth metric foreground/background weights."""
        n_pts = pts.shape[0]
        uniform_w = torch.ones((1, n_pts), dtype=pts.dtype, device=pts.device)
        r_ego, t_ego = optimize_se3_irls(
            p=pts,
            q=target_pts,
            weights=uniform_w,
            num_iters=self.ego_irls_iters,
            huber_delta=self.ego_motion_threshold,
            damping=self.damping,
            differentiable_last_step=False,
        )
        ego_pred = apply_se3(r_ego, t_ego, pts)[0]  # [N, 3]
        ego_residual = torch.linalg.norm(ego_pred - target_pts, dim=-1)  # [N] in meters

        # Smooth sigmoid transition around ego_motion_threshold (e.g. 5 cm / frame)
        dyn_prob = torch.sigmoid((ego_residual - self.ego_motion_threshold) / 0.02)
        return self.background_sample_weight + self.foreground_boost * dyn_prob

    def _single_sample_loss(
        self,
        pts: Tensor,
        mask_probs: Tensor,
        flow: Tensor,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        device = mask_probs.device
        if valid_mask is not None:
            valid_mask = valid_mask.to(device).bool()
            pts = pts[valid_mask]
            mask_probs = mask_probs[:, valid_mask]
            flow = flow[valid_mask]

        if pts.shape[0] < 4:
            return mask_probs.sum() * 0.0

        # Run SE(3) manifold optimization and Huber residuals in full precision even under bf16-mixed.
        with torch.amp.autocast(device_type=device.type, enabled=False):
            pts = pts.float()
            mask_probs = mask_probs.float()
            flow = flow.float()

            # Uniform subsampling for speed (applied consistently to pts, mask, flow)
            if self.downsample_ratio > 1 and pts.shape[0] > self.downsample_ratio * 4:
                pts = pts[:: self.downsample_ratio]
                mask_probs = mask_probs[:, :: self.downsample_ratio]
                flow = flow[:: self.downsample_ratio]

            target_pts = pts + flow  # True metric target positions q = p + f (meters)

            with torch.no_grad():
                point_importance = self._compute_point_importance(pts, target_pts)  # [N]

            # Clamp mask probabilities safely to [0, 1] without any sqrt() singularity
            probs = mask_probs.clamp(min=0.0, max=1.0)  # [K, N]
            slot_weights = probs * point_importance.unsqueeze(0)  # [K, N]

            # Vectorized SE(3) manifold optimization for all K slots in parallel
            rot_k, trans_k = optimize_se3_irls(
                p=pts,
                q=target_pts,
                weights=slot_weights,
                num_iters=self.irls_iters,
                huber_delta=self.huber_delta,
                damping=self.damping,
                differentiable_last_step=self.differentiable_gn_step,
            )

            # Rigidly warped points [K, N, 3] -> Euclidean residual norms [K, N]
            pred_target_k = apply_se3(rot_k, trans_k, pts)
            residual_norm = torch.linalg.norm(
                pred_target_k - target_pts.unsqueeze(0), dim=-1
            )  # [K, N]
            # Safe smooth norm around 0 for backward when differentiable_gn_step=True
            if self.huber_delta > 0:
                per_slot_energy = huber_loss_from_norm(residual_norm, delta=self.huber_delta)
            else:
                per_slot_energy = 0.5 * residual_norm * residual_norm

            # Importance-weighted expected rigid residual across slots
            weighted_energy = (slot_weights * per_slot_energy).sum()
            rigid_loss = weighted_energy / point_importance.sum().clamp_min(1e-6)

            # Hinged marginal slot-entropy regularizer: only activates if effective slots < min_effective_slots
            if self.slot_entropy_weight > 0.0 and probs.shape[0] > 1:
                marginal = slot_weights.sum(dim=1) / point_importance.sum().clamp_min(1e-6)  # [K]
                marginal = marginal / marginal.sum().clamp_min(1e-6)
                entropy = -(marginal * torch.log(marginal.clamp_min(1e-8))).sum()
                target_entropy = math.log(min(self.min_effective_slots, float(probs.shape[0])))
                collapse_penalty = torch.relu(target_entropy - entropy)
                return rigid_loss + self.slot_entropy_weight * collapse_penalty

            return rigid_loss

    def forward(
        self,
        point_positions: Sequence[Tensor],
        masks: Sequence[Tensor],
        flows: Sequence[Tensor],
        valid_masks: Sequence[Tensor] | None = None,
    ) -> Tensor:
        """Compute batch-averaged SE(3) rigid flow smoothness loss."""
        batch_size = len(point_positions)
        if batch_size == 0:
            return torch.tensor(0.0)

        device = masks[0].device
        losses: list[Tensor] = []
        for b in range(batch_size):
            v_mask = valid_masks[b] if valid_masks is not None else None
            sample_loss = self._single_sample_loss(
                pts=point_positions[b].to(device),
                mask_probs=masks[b].to(device),
                flow=flows[b].to(device),
                valid_mask=v_mask,
            )
            losses.append(sample_loss)

        return torch.stack(losses).mean()
