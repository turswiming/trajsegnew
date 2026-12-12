"""DeltaFlowSeg: Shared Sparse Voxel UNet + Voxel-level MaskFormer + full-point upsampling."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from trajseg.core import PointBatch, SegPrediction, compute_grid_size
from trajseg.modeling.backbones import SparseVoxelNet, build_voxel_backbone
from trajseg.modeling.heads import MaskFormerHead


def _scatter_mean_by_index(values: Tensor, index: Tensor, num_groups: int) -> Tensor:
    """Compute exact per-voxel mean for `[M, ...]` tensors given inverse map `index` `[M]`."""
    if num_groups == 0:
        return values.new_empty((0, *values.shape[1:]))
    flat = values.reshape(values.shape[0], -1)
    out = flat.new_zeros((num_groups, flat.shape[1]))
    out.index_add_(0, index, flat)
    counts = torch.zeros((num_groups,), dtype=flat.dtype, device=flat.device)
    counts.index_add_(0, index, torch.ones((index.shape[0],), dtype=flat.dtype, device=flat.device))
    out = out / counts.clamp_min(1.0).unsqueeze(1)
    return out.reshape((num_groups, *values.shape[1:]))


class DeltaFlowSeg(nn.Module):
    """Single-frame 3D point cloud instance segmentation network operating in uniform voxel space.

    In default `query_level="voxel"` mode:
    1. Raw points are encoded onto a spatially uniform 3D sparse voxel grid (`SparseVoxelNet` + `MinkUNet`).
    2. `MaskFormerHead` cross-attends strictly to those uniform voxels and predicts per-voxel
       masks `[K, V]` (used directly by voxel-level training losses).
    3. Every valid raw point inherits its voxel's logits via `voxel_logits[:, point_to_voxel]`
       for full-resolution evaluation and inference (100% consistent with training, zero
       untrained branches, zero train/val distribution shift).
    """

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
        input_pos_enc: bool = True,
        mask_temperature: float = 0.07,
        mask_embed_dim: int | None = None,
        backbone_type: str = "spconv",
        query_level: str = "voxel",
    ) -> None:
        super().__init__()
        if query_level not in {"voxel", "point"}:
            raise ValueError(f"Unknown query_level '{query_level}'. Expected 'voxel' or 'point'.")
        self.voxel_size = tuple(float(v) for v in voxel_size)
        self.point_cloud_range = tuple(float(v) for v in point_cloud_range)
        self.voxel_spatial_shape = compute_grid_size(self.point_cloud_range, self.voxel_size)
        self.mask_temperature = float(mask_temperature)
        self.query_level = query_level

        point_output_ch = int(planes[0])
        voxel_output_ch = int(planes[-1])
        self.voxel_output_ch = voxel_output_ch
        self.combined_feature_dim = voxel_output_ch + point_output_ch

        self.pc2voxel = SparseVoxelNet(
            voxel_size=self.voxel_size,
            grid_size_xyz=self.voxel_spatial_shape,
            point_cloud_range=self.point_cloud_range,
            feat_channels=point_output_ch,
        )
        self.backbone = build_voxel_backbone(planes, num_layer, backbone_type=backbone_type)

        mask_feat_dim = voxel_output_ch if query_level == "voxel" else self.combined_feature_dim
        self.mask_feat_dim = mask_feat_dim
        self.mask_embed_dim = int(mask_embed_dim) if mask_embed_dim is not None else mask_feat_dim
        self.mf_head = MaskFormerHead(
            n_slot=n_slot,
            input_dim=mask_feat_dim,
            n_transformer_layer=n_transformer_layer,
            transformer_embed_dim=transformer_embed_dim,
            transformer_n_head=transformer_n_head,
            transformer_hidden_dim=transformer_embed_dim,
            input_pos_enc=input_pos_enc,
        )

        # Optional 2-layer signed projection (NO final ReLU) so voxel/point mask features
        # span the full signed hypersphere S^{D-1} instead of MinkUNet's post-ReLU positive cone.
        self.mask_feat_proj: nn.Module | None = (
            nn.Sequential(
                nn.Linear(mask_feat_dim, self.mask_embed_dim),
                nn.ReLU(inplace=True),
                nn.Linear(self.mask_embed_dim, self.mask_embed_dim),
            )
            if mask_embed_dim is not None
            else None
        )

        self.object_mlp = nn.Sequential(
            nn.Conv1d(transformer_embed_dim, transformer_embed_dim, kernel_size=1),
            nn.GroupNorm(num_groups=4, num_channels=transformer_embed_dim),
            nn.ReLU(inplace=True),
            nn.Conv1d(transformer_embed_dim, self.mask_embed_dim, kernel_size=1),
        )

    def _decode_slots(
        self,
        token_feats_list: list[Tensor],
        token_pos_list: list[Tensor],
        feat_dim: int,
        pos_dtype: torch.dtype,
    ) -> Tensor:
        batch_size = len(token_feats_list)
        device = token_feats_list[0].device
        feat_dtype = token_feats_list[0].dtype
        max_tokens = max((t.shape[0] for t in token_feats_list), default=0)

        padded_feats = torch.zeros((batch_size, max_tokens, feat_dim), dtype=feat_dtype, device=device)
        padded_pos = torch.zeros((batch_size, max_tokens, 3), dtype=pos_dtype, device=device)
        real_mask = torch.zeros((batch_size, max_tokens), dtype=torch.bool, device=device)

        for b in range(batch_size):
            n_tok = token_feats_list[b].shape[0]
            if n_tok > 0:
                padded_feats[b, :n_tok] = token_feats_list[b]
                padded_pos[b, :n_tok] = token_pos_list[b]
                real_mask[b, :n_tok] = True

        key_padding_mask = ~real_mask
        # Avoid all-masked attention NaNs without CPU-GPU sync (`.any()`).
        all_padded = key_padding_mask.all(dim=1)
        if max_tokens > 0:
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[:, 0] = key_padding_mask[:, 0] & (~all_padded)

        slots = self.mf_head(padded_feats, padded_pos, key_padding_mask=key_padding_mask)
        return self.object_mlp(slots.transpose(1, 2))  # [B, C_mask, K]

    def forward(self, batch: PointBatch) -> SegPrediction:
        pc_list = batch.points
        batch_size = len(pc_list)
        if batch_size == 0:
            return SegPrediction([], [], [], [], [], [], [])

        device = pc_list[0].device
        dtype = pc_list[0].dtype

        # 1. Optional input masking (e.g., val-time unsupervised ground removal while keeping
        #    full raw point cloud indexing for fair OGC evaluation) + dynamic voxelization.
        input_masks = batch.input_masks
        if input_masks is not None:
            orig_idx_list: list[Tensor] = []
            pc_in_list: list[Tensor] = []
            for b, pc in enumerate(pc_list):
                in_m = input_masks[b].to(device=pc.device, dtype=torch.bool)
                orig_idx = torch.nonzero(in_m, as_tuple=False).squeeze(-1)
                orig_idx_list.append(orig_idx)
                pc_in_list.append(pc[orig_idx])
        else:
            orig_idx_list = []
            pc_in_list = pc_list

        voxel_info_list = self.pc2voxel.voxelizer(pc_in_list)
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

        # 2. Compute exact per-voxel mean 3D coordinates & split voxel outputs per sample
        voxel_feats_per_sample: list[Tensor] = []
        voxel_pos_per_sample: list[Tensor] = []
        valid_point_idxes_list: list[Tensor] = []
        point_features_list: list[Tensor] = []

        voxel_offset = 0
        for b in range(batch_size):
            v_count = voxel_counts[b]
            b_voxel_feats = backbone_voxel_feats[voxel_offset : voxel_offset + v_count]
            voxel_offset += v_count

            p2v = point_to_voxel_list[b]
            valid_pts = voxel_info_list[b]["points"]
            valid_idx = voxel_info_list[b]["point_idxes"]
            if input_masks is not None:
                valid_idx = orig_idx_list[b][valid_idx]
            v_pos = _scatter_mean_by_index(valid_pts, p2v, v_count)

            voxel_feats_per_sample.append(b_voxel_feats)
            voxel_pos_per_sample.append(v_pos)
            valid_point_idxes_list.append(valid_idx)

            if self.query_level == "point":
                if p2v.numel() > 0:
                    combined = torch.cat([b_voxel_feats[p2v], point_feats_list[b]], dim=-1)
                else:
                    combined = torch.empty(
                        (0, self.combined_feature_dim),
                        dtype=backbone_voxel_feats.dtype,
                        device=device,
                    )
                point_features_list.append(combined)

        max_voxels = max(voxel_counts, default=0)
        if max_voxels == 0:
            zero_logits = [
                torch.zeros((self.mf_head.n_slot, pc.shape[0]), dtype=dtype, device=device)
                for pc in pc_list
            ]
            empty_v_masks = [
                torch.empty((self.mf_head.n_slot, 0), dtype=dtype, device=device) for _ in pc_list
            ]
            return SegPrediction(
                mask_logits=zero_logits,
                pred_masks=[F.softmax(lg, dim=0) for lg in zero_logits],
                valid_masks=[
                    torch.zeros((pc.shape[0],), dtype=torch.bool, device=device) for pc in pc_list
                ],
                voxel_points=voxel_pos_per_sample,
                voxel_pred_masks=empty_v_masks,
                point_to_voxel=point_to_voxel_list,
                valid_point_idxes=valid_point_idxes_list,
            )

        # 3. Decode object slots
        if self.query_level == "voxel":
            slot_proj = self._decode_slots(
                voxel_feats_per_sample,
                voxel_pos_per_sample,
                feat_dim=self.voxel_output_ch,
                pos_dtype=dtype,
            )
        else:
            slot_proj = self._decode_slots(
                point_features_list,
                [info["points"] for info in voxel_info_list],
                feat_dim=self.combined_feature_dim,
                pos_dtype=dtype,
            )

        # 4. Compute per-voxel masks (for uniform voxel losses) & upsample to full-resolution points
        # Run final cosine projection & softmax in FP32 so probabilities/logits avoid 7-bit BF16 quantization.
        num_slots = slot_proj.shape[2]
        out_logits: list[Tensor] = []
        out_probs: list[Tensor] = []
        out_valid: list[Tensor] = []
        out_voxel_probs: list[Tensor] = []

        with torch.amp.autocast(device_type=device.type, enabled=False):
            slot_proj_f32 = slot_proj.float()
            for b in range(batch_size):
                n_orig = pc_list[b].shape[0]
                full_logits = torch.zeros((num_slots, n_orig), dtype=torch.float32, device=device)
                valid_mask = torch.zeros((n_orig,), dtype=torch.bool, device=device)
                p2v = point_to_voxel_list[b]
                valid_idx = valid_point_idxes_list[b]

                slot_norm = F.normalize(slot_proj_f32[b], dim=0, eps=1e-6)  # [D_embed, K]
                if self.query_level == "voxel":
                    v_feats = voxel_feats_per_sample[b]
                    if v_feats.shape[0] > 0:
                        v_embed = (
                            self.mask_feat_proj(v_feats.float())
                            if self.mask_feat_proj is not None
                            else v_feats.float()
                        )
                        v_norm = F.normalize(v_embed, dim=1, eps=1e-6)
                        v_logits = (
                            torch.einsum("ck,vc->kv", slot_norm, v_norm) / self.mask_temperature
                        )
                        v_probs = F.softmax(v_logits, dim=0)
                        # Upsample exact voxel logits to every original valid point
                        full_logits[:, valid_idx] = v_logits[:, p2v]
                        valid_mask[valid_idx] = True
                        if input_masks is not None:
                            # Assign ground-filtered points to the dominant (background) slot so
                            # they neither create a phantom slot nor contaminate small object slots.
                            dom_slot = v_probs.mean(dim=1).argmax()
                            filtered_mask = ~valid_mask
                            full_logits[dom_slot, filtered_mask] = 10.0
                    else:
                        v_probs = torch.empty((num_slots, 0), dtype=torch.float32, device=device)
                    out_voxel_probs.append(v_probs)
                else:
                    comb_b = point_features_list[b]
                    if comb_b.shape[0] > 0:
                        p_embed = (
                            self.mask_feat_proj(comb_b.float())
                            if self.mask_feat_proj is not None
                            else comb_b.float()
                        )
                        f_norm = F.normalize(p_embed, dim=1, eps=1e-6)
                        p_logits = (
                            torch.einsum("ck,nc->kn", slot_norm, f_norm) / self.mask_temperature
                        )
                        full_logits[:, valid_idx] = p_logits
                        valid_mask[valid_idx] = True
                        p_probs = F.softmax(p_logits, dim=0)
                        v_probs = _scatter_mean_by_index(
                            p_probs.transpose(0, 1), p2v, voxel_counts[b]
                        ).transpose(0, 1)
                    else:
                        v_probs = torch.empty((num_slots, 0), dtype=torch.float32, device=device)
                    out_voxel_probs.append(v_probs)

                out_logits.append(full_logits)
                out_probs.append(F.softmax(full_logits, dim=0))
                out_valid.append(valid_mask)

        return SegPrediction(
            mask_logits=out_logits,
            pred_masks=out_probs,
            valid_masks=out_valid,
            voxel_points=voxel_pos_per_sample,
            voxel_pred_masks=out_voxel_probs,
            point_to_voxel=point_to_voxel_list,
            valid_point_idxes=valid_point_idxes_list,
        )
