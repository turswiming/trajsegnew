"""DeltaFlowSeg: Sparse Voxel UNet + MaskFormer head for 3D instance segmentation."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from trajseg.config import compute_grid_size
from trajseg.models.maskformer import MaskFormerHead
from trajseg.models.minkunet import build_voxel_backbone
from trajseg.models.voxel_encoder import SparseVoxelNet


class DeltaFlowSeg(nn.Module):
    """Single-frame 3D point cloud instance segmentation network."""

    def __init__(
        self,
        voxel_size: Sequence[float] = (0.2, 0.2, 0.2),
        point_cloud_range: Sequence[float] = (-51.2, -51.2, -3.0, 51.2, 51.2, 4.2),
        planes: Sequence[int] = (16, 32, 64, 128, 256, 256, 128, 64, 32, 16),
        num_layer: Sequence[int] = (2, 2, 2, 2, 2, 2, 2, 2, 2),
        n_slot: int = 32,
        transformer_embed_dim: int = 256,
        n_transformer_layer: int = 2,
        transformer_n_head: int = 8,
        input_pos_enc: bool = False,
        mask_temperature: float = 0.05,
        backbone_type: str = "auto",
        use_padding_mask: bool = False,
    ) -> None:
        super().__init__()
        self.voxel_size = tuple(float(v) for v in voxel_size)
        self.point_cloud_range = tuple(float(v) for v in point_cloud_range)
        self.voxel_spatial_shape = compute_grid_size(self.point_cloud_range, self.voxel_size)
        self.mask_temperature = float(mask_temperature)
        self.use_padding_mask = bool(use_padding_mask)

        point_output_ch = int(planes[0])
        voxel_output_ch = int(planes[-1])
        self.combined_feature_dim = voxel_output_ch + point_output_ch

        self.pc2voxel = SparseVoxelNet(
            voxel_size=self.voxel_size,
            grid_size_xyz=self.voxel_spatial_shape,
            point_cloud_range=self.point_cloud_range,
            feat_channels=point_output_ch,
        )
        self.backbone = build_voxel_backbone(planes, num_layer, backbone_type=backbone_type)

        self.mf_head = MaskFormerHead(
            n_slot=n_slot,
            input_dim=self.combined_feature_dim,
            n_transformer_layer=n_transformer_layer,
            transformer_embed_dim=transformer_embed_dim,
            transformer_n_head=transformer_n_head,
            transformer_hidden_dim=transformer_embed_dim,
            input_pos_enc=input_pos_enc,
        )

        self.object_mlp = nn.Sequential(
            nn.Conv1d(transformer_embed_dim, transformer_embed_dim, kernel_size=1),
            nn.GroupNorm(num_groups=4, num_channels=transformer_embed_dim),
            nn.ReLU(inplace=True),
            nn.Conv1d(transformer_embed_dim, self.combined_feature_dim, kernel_size=1),
        )

    def forward(self, batch_dict: dict[str, Tensor]) -> dict[str, Tensor]:
        """Run forward pass on packed point dictionary `{'coord': [N_tot, 3], 'batch': [N_tot]}`."""
        coords = batch_dict["coord"]
        batch_idxs = batch_dict["batch"]
        device = coords.device

        if coords.shape[0] == 0:
            empty_masks = coords.new_empty((self.mf_head.n_slot, 0))
            return {
                "mask_logits": empty_masks,
                "pred_masks": empty_masks,
                "valid_point_mask": torch.empty((0,), dtype=torch.bool, device=device),
                "upsampled_batch": batch_idxs,
            }

        batch_size = int(batch_idxs.max().item()) + 1
        pc_list = [coords[batch_idxs == b] for b in range(batch_size)]

        # 1. Dynamic voxelization + sparse backbone (zero dense 3D allocation!)
        voxel_info_list = self.pc2voxel.voxelizer(pc_list)
        (
            voxel_feats_sp,
            coors_batch_sp,
            point_feats_list,
            point_to_voxel_list,
            voxel_counts,
        ) = self.pc2voxel.process_batch(voxel_info_list)

        backbone_voxel_feats = self.backbone(
            voxel_feats_sp,
            coors_batch_sp,
            self.voxel_spatial_shape,
            batch_size,
        )

        # 2. Gather per-point features directly via point_to_voxel inverse map
        point_features_list: list[Tensor] = []
        voxel_offset = 0
        for b in range(batch_size):
            v_count = voxel_counts[b]
            b_voxel_feats = backbone_voxel_feats[voxel_offset : voxel_offset + v_count]
            voxel_offset += v_count

            p2v = point_to_voxel_list[b]
            if p2v.numel() > 0:
                interp_voxel_feats = b_voxel_feats[p2v]
                combined = torch.cat([interp_voxel_feats, point_feats_list[b]], dim=-1)
            else:
                combined = coords.new_empty((0, self.combined_feature_dim))
            point_features_list.append(combined)

        # 3. Pad variable-length point clouds for MaskFormer Transformer
        max_points = max((p.shape[0] for p in point_features_list), default=0)
        if max_points == 0:
            zero_logits = coords.new_zeros((self.mf_head.n_slot, coords.shape[0]))
            return {
                "mask_logits": zero_logits,
                "pred_masks": F.softmax(zero_logits, dim=0),
                "valid_point_mask": torch.zeros(coords.shape[0], dtype=torch.bool, device=device),
                "upsampled_batch": batch_idxs,
            }

        padded_feats = coords.new_zeros((batch_size, max_points, self.combined_feature_dim))
        padded_pos = coords.new_zeros((batch_size, max_points, 3))
        real_points_mask = torch.zeros((batch_size, max_points), dtype=torch.bool, device=device)

        for b in range(batch_size):
            n_pts = point_features_list[b].shape[0]
            if n_pts > 0:
                padded_feats[b, :n_pts] = point_features_list[b]
                padded_pos[b, :n_pts] = voxel_info_list[b]["points"]
                real_points_mask[b, :n_pts] = True

        key_padding_mask = ~real_points_mask if self.use_padding_mask else None
        # Guard against all-padded rows in MultiheadAttention
        if key_padding_mask is not None:
            all_padded = key_padding_mask.all(dim=1)
            if all_padded.any():
                key_padding_mask = key_padding_mask.clone()
                key_padding_mask[all_padded, 0] = False

        slots = self.mf_head(padded_feats, padded_pos, key_padding_mask=key_padding_mask)
        slot_proj = self.object_mlp(slots.transpose(1, 2))  # [B, C, K]

        mask_logits_padded = (
            torch.einsum(
                "bnc,bck->bnk",
                F.normalize(padded_feats, dim=2, eps=1e-6),
                F.normalize(slot_proj, dim=1, eps=1e-6),
            )
            / self.mask_temperature
        )

        # 4. Scatter back to original per-sample point ordering
        num_slots = mask_logits_padded.shape[2]
        full_logits_list: list[Tensor] = []
        valid_mask_list: list[Tensor] = []

        for b in range(batch_size):
            n_orig = pc_list[b].shape[0]
            full_logits = coords.new_zeros((n_orig, num_slots))
            valid_mask = torch.zeros((n_orig,), dtype=torch.bool, device=device)
            n_valid = point_features_list[b].shape[0]
            if n_valid > 0:
                point_idxes = voxel_info_list[b]["point_idxes"]
                full_logits[point_idxes] = mask_logits_padded[b, :n_valid]
                valid_mask[point_idxes] = True
            full_logits_list.append(full_logits)
            valid_mask_list.append(valid_mask)

        final_logits = torch.cat(full_logits_list, dim=0).permute(1, 0).contiguous()  # [K, N_tot]
        final_probs = F.softmax(final_logits, dim=0)
        valid_point_mask = torch.cat(valid_mask_list, dim=0)

        return {
            "mask_logits": final_logits,
            "pred_masks": final_probs,
            "valid_point_mask": valid_point_mask,
            "upsampled_batch": batch_idxs,
        }
