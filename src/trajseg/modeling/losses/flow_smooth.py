"""SE(3) rigid-body manifold flow smoothness loss."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
from torch import Tensor

from trajseg.math import (
    apply_se3,
    estimate_ego_motion_se3,
    huber_loss_from_norm,
    optimize_se3_irls,
)


class FlowSmoothLoss(nn.Module):
    """SE(3) manifold flow smoothness loss with ego-motion foreground weighting & anti-collapse."""

    def __init__(
        self,
        downsample_ratio: int = 4,
        irls_iters: int = 3,
        huber_delta: float = 0.08,
        damping: float = 1e-3,
        ego_irls_iters: int = 4,
        ego_motion_threshold: float = 0.05,
        ego_motion_temperature: float = 0.02,
        background_sample_weight: float = 0.15,
        foreground_boost: float = 4.0,
        fg_bg_balance: float | None = None,
        ego_anchor_slot0: bool = False,
        unused_fg_margin: float = 0.02,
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
        self.ego_motion_temperature = float(ego_motion_temperature)
        self.background_sample_weight = float(background_sample_weight)
        self.foreground_boost = float(foreground_boost)
        self.fg_bg_balance = float(fg_bg_balance) if fg_bg_balance is not None else None
        self.ego_anchor_slot0 = bool(ego_anchor_slot0)
        self.unused_fg_margin = float(unused_fg_margin)
        self.slot_entropy_weight = float(slot_entropy_weight)
        self.min_effective_slots = float(min_effective_slots)
        self.differentiable_gn_step = bool(differentiable_gn_step)

    def _compute_ego_and_motion_weights(
        self,
        pts: Tensor,
        flow: Tensor,
        valid_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return `(r_ego, t_ego, point_importance, dyn_prob)` using purely self-supervised ego SE(3)."""
        target_pts = pts + flow
        r_ego, t_ego = estimate_ego_motion_se3(
            pts,
            target_pts,
            num_iters=self.ego_irls_iters,
            huber_delta=self.ego_motion_threshold,
            damping=self.damping,
            downsample_ratio=4,
            valid_mask=valid_mask,
        )
        ego_pred = apply_se3(r_ego.unsqueeze(0), t_ego.unsqueeze(0), pts)[0]
        ego_residual = torch.linalg.norm(ego_pred - target_pts, dim=-1)
        # Strictly 0 for ego_residual <= threshold (eliminates static-road leakage across ~35k
        # stationary voxels), smoothly ramping to 1 over ~2 * ego_motion_temperature.
        excess = (ego_residual - self.ego_motion_threshold).clamp_min(0.0)
        dyn_prob = torch.tanh(excess / max(self.ego_motion_temperature, 1e-6))
        importance = self.background_sample_weight + self.foreground_boost * dyn_prob
        if valid_mask is not None:
            valid_f = valid_mask.to(importance.dtype)
            dyn_prob = dyn_prob * valid_f
            importance = importance * valid_f
        return r_ego, t_ego, importance, dyn_prob

    def _compute_motion_weights(
        self,
        pts: Tensor,
        flow: Tensor,
        valid_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return `(point_importance, dyn_prob)` both zeroed on invalid/non-finite points."""
        _, _, importance, dyn_prob = self._compute_ego_and_motion_weights(
            pts, flow, valid_mask=valid_mask
        )
        return importance, dyn_prob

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

        # Run SE(3) optimization and Huber residuals in full precision even under bf16-mixed.
        with torch.amp.autocast(device_type=device.type, enabled=False):
            pts = pts.float()
            mask_probs = mask_probs.float()
            flow = flow.float()

            if self.downsample_ratio > 1 and pts.shape[0] > self.downsample_ratio * 4:
                pts = pts[:: self.downsample_ratio]
                mask_probs = mask_probs[:, :: self.downsample_ratio]
                flow = flow[:: self.downsample_ratio]

            # Zero-sync non-finite filtering: sanitize coordinates and zero importance on NaN/Inf.
            finite_mask = torch.isfinite(pts).all(dim=-1) & torch.isfinite(flow).all(dim=-1)
            pts = torch.where(finite_mask.unsqueeze(-1), pts, torch.zeros_like(pts))
            flow = torch.where(finite_mask.unsqueeze(-1), flow, torch.zeros_like(flow))

            target_pts = pts + flow
            with torch.no_grad():
                r_ego, t_ego, point_importance, dyn_prob = self._compute_ego_and_motion_weights(
                    pts, flow, valid_mask=finite_mask
                )

            probs = mask_probs.clamp(min=0.0, max=1.0)
            slot_weights = probs * point_importance.unsqueeze(0)

            if self.ego_anchor_slot0 and probs.shape[0] > 1:
                # Anchor slot 0 to the self-supervised static ego-motion SE(3), and fit foreground
                # slots 1..K-1 strictly on dynamic points so a giant road-contaminated slot can
                # never hijack a moving car's SE(3) (eliminates reward hacking).
                fg_fit_weights = probs[1:] * dyn_prob.unsqueeze(0)
                rot_fg, trans_fg = optimize_se3_irls(
                    p=pts,
                    q=target_pts,
                    weights=fg_fit_weights,
                    num_iters=self.irls_iters,
                    huber_delta=self.huber_delta,
                    damping=self.damping,
                    differentiable_last_step=self.differentiable_gn_step,
                )
                rot_k = torch.cat([r_ego.unsqueeze(0), rot_fg], dim=0)
                trans_k = torch.cat([t_ego.unsqueeze(0), trans_fg], dim=0)
            else:
                fg_fit_weights = None
                rot_k, trans_k = optimize_se3_irls(
                    p=pts,
                    q=target_pts,
                    weights=slot_weights,
                    num_iters=self.irls_iters,
                    huber_delta=self.huber_delta,
                    damping=self.damping,
                    differentiable_last_step=self.differentiable_gn_step,
                )

            pred_target_k = apply_se3(rot_k, trans_k, pts)
            residual_norm = torch.linalg.norm(pred_target_k - target_pts.unsqueeze(0), dim=-1)
            if self.huber_delta > 0:
                per_slot_energy = huber_loss_from_norm(residual_norm, delta=self.huber_delta)
            else:
                per_slot_energy = 0.5 * residual_norm * residual_norm

            if fg_fit_weights is not None and self.unused_fg_margin > 0.0:
                # Empty foreground slots fall back to (I, 0) in optimize_se3_irls; add a small
                # margin so inactive foreground slots never accidentally steal static background.
                unused_fg = fg_fit_weights.sum(dim=1, keepdim=True) <= 1e-2
                fg_energy = torch.where(
                    unused_fg,
                    per_slot_energy[1:] + self.unused_fg_margin,
                    per_slot_energy[1:],
                )
                per_slot_energy = torch.cat([per_slot_energy[:1], fg_energy], dim=0)

            if self.fg_bg_balance is not None:
                # Balance dynamic foreground mean vs static background mean so 96% static road
                # points cannot drown out gradient signal on small moving foreground objects.
                per_point_energy = (probs * per_slot_energy).sum(dim=0)  # [N]
                valid_f = finite_mask.to(pts.dtype)
                fg_w = dyn_prob
                bg_w = (1.0 - dyn_prob) * valid_f
                fg_mass = fg_w.sum()
                bg_mass = bg_w.sum()
                fg_mean = (fg_w * per_point_energy).sum() / fg_mass.clamp_min(1.0)
                bg_mean = (bg_w * per_point_energy).sum() / bg_mass.clamp_min(1.0)
                # Smoothly gate fg term to 0 on pure-static frames (avoid noise amplification).
                fg_gate = (fg_mass / 20.0).clamp(0.0, 1.0)
                eff_alpha = self.fg_bg_balance * fg_gate
                rigid_loss = eff_alpha * fg_mean + (1.0 - eff_alpha) * bg_mean
            else:
                weighted_energy = (slot_weights * per_slot_energy).sum()
                rigid_loss = weighted_energy / point_importance.sum().clamp_min(1e-6)

            if self.slot_entropy_weight > 0.0 and probs.shape[0] > 1:
                marginal = slot_weights.sum(dim=1) / point_importance.sum().clamp_min(1e-6)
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
        if not point_positions:
            return torch.tensor(0.0)
        device = masks[0].device
        losses = [
            self._single_sample_loss(
                pts=point_positions[b].to(device),
                mask_probs=masks[b].to(device),
                flow=flows[b].to(device),
                valid_mask=valid_masks[b] if valid_masks is not None else None,
            )
            for b in range(len(point_positions))
        ]
        return torch.stack(losses).mean()
