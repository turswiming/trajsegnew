"""Flow smoothness loss (modularized baseline prior to SE(3) manifold upgrade)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class FlowSmoothLoss(nn.Module):
    """Per-segment affine flow reconstruction loss (baseline)."""

    def __init__(
        self,
        each_mask_item_gradient: float = 1.0,
        sum_mask_item_gradient: float = 0.0,
        each_mask_item_loss: str = "L2",
        sum_mask_item_loss: str = "L2",
        square_mask: bool = True,
        normalize_flow: bool = True,
        singular_value_loss_gradient: float = 0.0,
        downsample_ratio: int = 4,
        **_kwargs,
    ) -> None:
        super().__init__()
        total_grad = each_mask_item_gradient + sum_mask_item_gradient
        if total_grad > 0:
            self.each_mask_item_gradient = each_mask_item_gradient / total_grad
            self.sum_mask_item_gradient = sum_mask_item_gradient / total_grad
        else:
            self.each_mask_item_gradient = 0.0
            self.sum_mask_item_gradient = 0.0

        self.square_mask = square_mask
        self.normalize_flow = normalize_flow
        self.singular_value_loss_gradient = singular_value_loss_gradient
        self.downsample_ratio = max(1, int(downsample_ratio))

        self.each_mask_criterion = self._make_criterion(each_mask_item_loss)
        self.sum_mask_criterion = self._make_criterion(sum_mask_item_loss)

    @staticmethod
    def _make_criterion(name: str) -> nn.Module:
        if name.lower() == "l1":
            return nn.L1Loss(reduction="none")
        if name.lower() == "l2":
            return nn.MSELoss(reduction="none")
        raise ValueError(f"Invalid loss criterion: {name}")

    def forward(
        self,
        point_positions: Sequence[Tensor],
        masks: Sequence[Tensor],
        flows: Sequence[Tensor],
        singular_value_loss: bool = False,
    ) -> Tensor:
        batch_size = len(point_positions)
        if batch_size == 0:
            return torch.tensor(0.0)

        device = masks[0].device
        total_loss = torch.tensor(0.0, device=device)

        for b in range(batch_size):
            pts = point_positions[b].to(device)
            mask_b = masks[b].to(device)
            flow_b = flows[b].to(device)

            if pts.shape[0] == 0:
                continue

            with torch.no_grad():
                pts_h = torch.cat([pts, torch.ones((pts.shape[0], 1), device=device)], dim=1)
                flow_h = torch.cat([flow_b, torch.zeros((flow_b.shape[0], 1), device=device)], dim=1)
                tf = torch.linalg.lstsq(pts_h, pts_h + flow_h).solution
                flow_tf = (tf.T @ pts_h.T).T - pts_h
                mag = torch.linalg.norm(flow_tf[:, :3] - flow_b, dim=1)
                threshold = torch.quantile(mag, 0.6)
                mag_mask = mag >= threshold

            sub_pts = pts[mag_mask][:: self.downsample_ratio]
            sub_mask = mask_b[:, mag_mask][:, :: self.downsample_ratio]
            sub_flow = flow_b[mag_mask][:: self.downsample_ratio]
            if sub_pts.shape[0] == 0:
                continue

            total_loss = total_loss + self._process_single_sample(
                sub_pts, sub_mask, sub_flow, singular_value_loss
            )

        return total_loss / batch_size

    def _process_single_sample(
        self,
        point_position_b: Tensor,
        mask_b: Tensor,
        scene_flow_b: Tensor,
        singular_value_loss: bool,
    ) -> Tensor:
        device = point_position_b.device
        n_pts = point_position_b.shape[0]
        num_slots = mask_b.shape[0]

        if self.normalize_flow:
            flow_std = scene_flow_b.std(dim=0).detach().max()
            scene_flow_b = scene_flow_b / (flow_std + 1e-1) * 10.0

        coords = torch.cat(
            [point_position_b, torch.ones((n_pts, 1), device=device, dtype=point_position_b.dtype)],
            dim=1,
        )
        flow_reconstruction = torch.zeros_like(scene_flow_b)
        one_batch_loss = torch.tensor(0.0, device=device)
        no_scale_loss = torch.tensor(0.0, device=device)

        for k in range(num_slots):
            mask_bk = mask_b[k]
            if self.square_mask:
                mask_bk = torch.sqrt(mask_bk)

            ek = coords * mask_bk.unsqueeze(-1)
            fk = scene_flow_b * mask_bk.unsqueeze(-1)
            theta = torch.linalg.lstsq(ek, fk, driver="gels").solution

            if singular_value_loss and self.singular_value_loss_gradient > 0:
                m_mat = theta[:3, :].T + torch.eye(3, device=device)
                _, singular_vals, _ = torch.linalg.svd(m_mat, full_matrices=False)
                no_scale_loss = no_scale_loss + (
                    F.mse_loss(singular_vals, torch.ones_like(singular_vals))
                    * self.singular_value_loss_gradient
                )

            if torch.isnan(theta).any():
                flow_reconstruction = flow_reconstruction + fk
                continue

            fk_hat = ek @ theta
            flow_reconstruction = flow_reconstruction + fk_hat

            if self.each_mask_item_gradient > 0:
                recon = self.each_mask_criterion(fk_hat, fk).mean(dim=-1)
                one_batch_loss = one_batch_loss + recon.sum() * self.each_mask_item_gradient / n_pts

        if self.sum_mask_item_gradient > 0:
            recon_total = self.sum_mask_criterion(scene_flow_b, flow_reconstruction)
            one_batch_loss = one_batch_loss + recon_total.sum() * self.sum_mask_item_gradient / n_pts

        return one_batch_loss + no_scale_loss
