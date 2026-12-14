"""DeltaFlowSeg: Shared Sparse Voxel UNet + Multi-scale Mask3D/MaskFormer + full-point upsampling."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from trajseg.core import PointBatch, SegPrediction, compute_grid_size
from trajseg.modeling.backbones import SparseVoxelNet, build_voxel_backbone
from trajseg.modeling.heads import FourierPositionalEncoding3D, Mask3DHead, MaskFormerHead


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

    In default `head_type="mask3d"`, `query_level="voxel"` mode:
    1. Raw points are encoded onto a spatially uniform 3D sparse voxel pyramid (`SparseVoxelNet` + `MinkUNet`).
    2. `Mask3DHead` initializes spatially anchored FPS queries (+ 1 global scene query) and iteratively
       refines them across coarse-to-fine pyramid scales (`1/16 -> 1/8 -> 1/4 -> 1/2`) via Masked
       Cross-Attention and 3D Fourier positional encoding.
    3. Final (and optional training auxiliary) per-voxel masks `[K, V]` are predicted against the
       full-res `1/1` voxel feature map, then upsampled to all valid raw points via `point_to_voxel`.
    """

    def __init__(
        self,
        voxel_size: Sequence[float] = (0.2, 0.2, 0.2),
        point_cloud_range: Sequence[float] = (-51.2, -51.2, -3.0, 51.2, 51.2, 4.2),
        planes: Sequence[int] = (16, 32, 64, 128, 256, 256, 128, 96, 64, 64),
        num_layer: Sequence[int] = (2, 2, 2, 2, 2, 2, 2, 2, 2),
        n_slot: int = 32,
        transformer_embed_dim: int = 256,
        n_transformer_layer: int = 8,
        transformer_n_head: int = 8,
        input_pos_enc: bool = True,
        mask_temperature: float = 0.07,
        mask_embed_dim: int | None = 128,
        backbone_type: str = "spconv",
        query_level: str = "voxel",
        head_type: str = "mask3d",
        query_init: str = "learned",
        masked_attention: bool = True,
        mask_head_type: str = "cosine_bias",
        vfe_mode: str = "mean",
        vfe_layers: int = 1,
        bottleneck_attn: bool = False,
    ) -> None:
        super().__init__()
        if query_level not in {"voxel", "point"}:
            raise ValueError(f"Unknown query_level '{query_level}'. Expected 'voxel' or 'point'.")
        if head_type not in {"mask3d", "maskformer"}:
            raise ValueError(f"Unknown head_type '{head_type}'. Expected 'mask3d' or 'maskformer'.")
        if mask_head_type not in {"cosine_bias", "dot", "cosine"}:
            raise ValueError(
                f"Unknown mask_head_type '{mask_head_type}'. "
                "Expected 'cosine_bias', 'dot', or 'cosine'."
            )
        if vfe_mode not in {"mean", "max", "max_mean"}:
            raise ValueError(f"Unknown vfe_mode '{vfe_mode}'. Expected 'mean', 'max', or 'max_mean'.")
        if int(vfe_layers) < 1:
            raise ValueError(f"vfe_layers must be >= 1, got {vfe_layers}")

        self.voxel_size = tuple(float(v) for v in voxel_size)
        self.point_cloud_range = tuple(float(v) for v in point_cloud_range)
        self.voxel_spatial_shape = compute_grid_size(self.point_cloud_range, self.voxel_size)
        self.mask_temperature = float(mask_temperature)
        self.query_level = query_level
        self.head_type = head_type
        self.mask_head_type = mask_head_type
        self.n_slot = int(n_slot)

        point_output_ch = int(planes[0])
        voxel_output_ch = int(planes[-1])
        self.voxel_output_ch = voxel_output_ch
        self.combined_feature_dim = voxel_output_ch + point_output_ch

        self.pc2voxel = SparseVoxelNet(
            voxel_size=self.voxel_size,
            grid_size_xyz=self.voxel_spatial_shape,
            point_cloud_range=self.point_cloud_range,
            feat_channels=point_output_ch,
            vfe_channels=(point_output_ch,) * int(vfe_layers),
            vfe_mode=vfe_mode,  # type: ignore[arg-type]
        )
        self.backbone = build_voxel_backbone(
            planes,
            num_layer,
            backbone_type=backbone_type,
            bottleneck_attn=bottleneck_attn,
        )

        mask_feat_dim = voxel_output_ch if query_level == "voxel" else self.combined_feature_dim
        self.mask_feat_dim = mask_feat_dim
        self.mask_embed_dim = int(mask_embed_dim) if mask_embed_dim is not None else mask_feat_dim

        if head_type == "mask3d":
            scale_channels = getattr(self.backbone, "multiscale_channels", (voxel_output_ch,))
            self.mask3d_head: Mask3DHead | None = Mask3DHead(
                n_slot=n_slot,
                scale_channels=scale_channels,
                voxel_size=self.voxel_size,
                point_cloud_range=self.point_cloud_range,
                spatial_shape=self.voxel_spatial_shape,
                n_transformer_layer=n_transformer_layer,
                transformer_embed_dim=transformer_embed_dim,
                transformer_n_head=transformer_n_head,
                transformer_hidden_dim=transformer_embed_dim * 2,
                query_init=query_init,
                masked_attention=masked_attention,
            )
            self.mf_head: MaskFormerHead | None = None
        else:
            self.mask3d_head = None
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
        # span the full signed space instead of MinkUNet's post-ReLU positive orthant.
        # In Mask3D mode, inject 3D Fourier PE into the mask feature map so identical objects
        # at different 3D locations receive distinct instance embeddings (breaking CNN translation
        # invariance cleanly without forcing MinkUNet to waste channels encoding raw xyz).
        self.mask_pos_enc: FourierPositionalEncoding3D | None = (
            FourierPositionalEncoding3D(
                embed_dim=self.mask_embed_dim,
                point_cloud_range=self.point_cloud_range,
                num_bands=6,
            )
            if head_type == "mask3d"
            else None
        )
        self.mask_feat_proj: nn.Module | None = (
            nn.Sequential(
                nn.Linear(mask_feat_dim, self.mask_embed_dim),
                nn.LayerNorm(self.mask_embed_dim),
                nn.GELU(),
                nn.Linear(self.mask_embed_dim, self.mask_embed_dim),
            )
            if mask_embed_dim is not None
            else None
        )
        self.mask_feat_norm: nn.Module | None = (
            nn.LayerNorm(self.mask_embed_dim) if mask_head_type == "dot" else None
        )
        if mask_head_type == "cosine_bias":
            self.logit_scale = nn.Parameter(
                torch.tensor(math.log(1.0 / self.mask_temperature), dtype=torch.float32)
            )
        else:
            self.logit_scale = None

        # In "dot" or "cosine_bias" mode, output an extra scalar channel per query for
        # permutation-equivariant per-slot logit bias (allows unused slots to cleanly turn off).
        slot_out_dim = self.mask_embed_dim + (1 if mask_head_type in {"dot", "cosine_bias"} else 0)
        self.object_mlp = nn.Sequential(
            nn.Conv1d(transformer_embed_dim, transformer_embed_dim, kernel_size=1),
            nn.GroupNorm(num_groups=4, num_channels=transformer_embed_dim),
            nn.ReLU(inplace=True),
            nn.Conv1d(transformer_embed_dim, slot_out_dim, kernel_size=1),
        )

    def _project_mask_features_fp32(
        self, raw_feats: Tensor, pos_xyz: Tensor | None = None
    ) -> Tensor:
        """Project voxel/point features (+ optional 3D Fourier PE) to FP32 mask embedding space."""
        if raw_feats.shape[0] == 0:
            return raw_feats.new_empty((0, self.mask_embed_dim), dtype=torch.float32)
        emb = (
            self.mask_feat_proj(raw_feats.float())
            if self.mask_feat_proj is not None
            else raw_feats.float()
        )
        if self.mask_pos_enc is not None and pos_xyz is not None:
            emb = emb + self.mask_pos_enc(pos_xyz.float())
        if self.mask_head_type == "dot":
            assert self.mask_feat_norm is not None
            return self.mask_feat_norm(emb)
        return F.normalize(emb, dim=1, eps=1e-6)

    def _compute_logits_fp32(self, slot_proj_b: Tensor, feat_emb_b: Tensor) -> Tensor:
        """Compute `[K, N]` FP32 mask logits from `[C_out, K]` slot projection and `[N, D]` feature embeds."""
        if feat_emb_b.shape[0] == 0:
            return feat_emb_b.new_empty((slot_proj_b.shape[1], 0), dtype=torch.float32)
        if self.mask_head_type == "dot":
            q_vec = slot_proj_b[: self.mask_embed_dim, :]  # [D, K]
            q_bias = slot_proj_b[self.mask_embed_dim :, :].transpose(0, 1)  # [K, 1]
            return torch.einsum("ck,nc->kn", q_vec, feat_emb_b) + q_bias
        if self.mask_head_type == "cosine_bias":
            assert self.logit_scale is not None
            q_vec = F.normalize(slot_proj_b[: self.mask_embed_dim, :], dim=0, eps=1e-6)  # [D, K]
            q_bias = slot_proj_b[self.mask_embed_dim :, :].transpose(0, 1)  # [K, 1]
            scale = self.logit_scale.float().exp().clamp(min=1.0, max=25.0)
            return scale * torch.einsum("ck,nc->kn", q_vec, feat_emb_b) + q_bias
        slot_norm = F.normalize(slot_proj_b, dim=0, eps=1e-6)  # [D, K]
        return torch.einsum("ck,nc->kn", slot_norm, feat_emb_b) / self.mask_temperature

    def _decode_slots_maskformer(
        self,
        token_feats_list: list[Tensor],
        token_pos_list: list[Tensor],
        feat_dim: int,
        pos_dtype: torch.dtype,
    ) -> Tensor:
        assert self.mf_head is not None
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
        return self.object_mlp(slots.transpose(1, 2))  # [B, C_out, K]

    def forward(
        self,
        batch: PointBatch,
        *,
        detach_point_outputs: bool = False,
    ) -> SegPrediction:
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

        if self.head_type == "mask3d":
            backbone_voxel_feats, multiscale_pyramid = self.backbone(
                voxel_feats_sp,
                coors_batch_sp,
                self.voxel_spatial_shape,
                batch_size,
                return_multiscale=True,
            )
        else:
            backbone_voxel_feats = self.backbone(
                voxel_feats_sp,
                coors_batch_sp,
                self.voxel_spatial_shape,
                batch_size,
            )
            multiscale_pyramid = []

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
                torch.zeros((self.n_slot, pc.shape[0]), dtype=dtype, device=device)
                for pc in pc_list
            ]
            empty_v_masks = [
                torch.empty((self.n_slot, 0), dtype=dtype, device=device) for _ in pc_list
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
                aux_voxel_logits=None,
            )

        # 3. Decode object slots & predict per-voxel / per-point masks in FP32
        aux_voxel_logits: list[list[Tensor]] | None = None
        final_voxel_logits_list: list[Tensor] | None = None

        if self.head_type == "mask3d":
            assert self.mask3d_head is not None
            with torch.amp.autocast(device_type=device.type, enabled=False):
                if self.query_level == "voxel":
                    v_embeds_per_sample = [
                        self._project_mask_features_fp32(vf, vp)
                        for vf, vp in zip(voxel_feats_per_sample, voxel_pos_per_sample, strict=True)
                    ]
                else:
                    v_embeds_per_sample = [
                        self._project_mask_features_fp32(
                            _scatter_mean_by_index(
                                point_features_list[b], point_to_voxel_list[b], voxel_counts[b]
                            ),
                            voxel_pos_per_sample[b],
                        )
                        for b in range(batch_size)
                    ]

            def _predict_voxel_logits(queries: Tensor) -> list[Tensor]:
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    q_proj = self.object_mlp(queries.float().transpose(1, 2))  # [B, C_out, K]
                    return [
                        self._compute_logits_fp32(q_proj[b], v_embeds_per_sample[b])
                        for b in range(batch_size)
                    ]

            final_queries, aux_list, final_voxel_logits_list = self.mask3d_head(
                scales=multiscale_pyramid,
                full_coors_bxyz=coors_batch_sp,
                voxel_pos_per_sample=voxel_pos_per_sample,
                voxel_counts=voxel_counts,
                batch_size=batch_size,
                predict_voxel_logits_fn=_predict_voxel_logits,
            )
            aux_voxel_logits = aux_list if aux_list else None
            with torch.amp.autocast(device_type=device.type, enabled=False):
                slot_proj_f32 = self.object_mlp(final_queries.float().transpose(1, 2))
        else:
            if self.query_level == "voxel":
                slot_proj = self._decode_slots_maskformer(
                    voxel_feats_per_sample,
                    voxel_pos_per_sample,
                    feat_dim=self.voxel_output_ch,
                    pos_dtype=dtype,
                )
            else:
                slot_proj = self._decode_slots_maskformer(
                    point_features_list,
                    [info["points"] for info in voxel_info_list],
                    feat_dim=self.combined_feature_dim,
                    pos_dtype=dtype,
                )
            slot_proj_f32 = slot_proj.float()

        # 4. Compute per-voxel masks (for uniform voxel losses) & upsample to full-resolution points
        num_slots = slot_proj_f32.shape[2]
        out_logits: list[Tensor] = []
        out_probs: list[Tensor] = []
        out_valid: list[Tensor] = []
        out_voxel_probs: list[Tensor] = []
        out_voxel_logits: list[Tensor] | None = [] if self.query_level == "voxel" else None

        with torch.amp.autocast(device_type=device.type, enabled=False):
            for b in range(batch_size):
                n_orig = pc_list[b].shape[0]
                full_logits = torch.zeros((num_slots, n_orig), dtype=torch.float32, device=device)
                valid_mask = torch.zeros((n_orig,), dtype=torch.bool, device=device)
                p2v = point_to_voxel_list[b]
                valid_idx = valid_point_idxes_list[b]

                if self.query_level == "voxel":
                    if final_voxel_logits_list is not None:
                        v_logits = final_voxel_logits_list[b]
                    else:
                        v_embed = self._project_mask_features_fp32(voxel_feats_per_sample[b])
                        v_logits = self._compute_logits_fp32(slot_proj_f32[b], v_embed)

                    if v_logits.shape[1] > 0:
                        v_probs = F.softmax(v_logits, dim=0)
                        src_logits = v_logits.detach() if detach_point_outputs else v_logits
                        src_probs = v_probs.detach() if detach_point_outputs else v_probs
                        # Upsample exact voxel logits & already-computed probabilities to valid points
                        # without recomputing `F.softmax` over `[K, N_points]` (2.6x fewer exponentials).
                        full_logits[:, valid_idx] = src_logits[:, p2v]
                        valid_mask[valid_idx] = True
                        full_probs = torch.full(
                            (num_slots, n_orig),
                            1.0 / float(max(num_slots, 1)),
                            dtype=torch.float32,
                            device=device,
                        )
                        full_probs[:, valid_idx] = src_probs[:, p2v]
                        if input_masks is not None:
                            # Assign ground-filtered points to the dominant (background) slot so
                            # they neither create a phantom slot nor contaminate small object slots.
                            dom_slot = v_probs.mean(dim=1).argmax()
                            filtered_mask = ~valid_mask
                            full_logits[dom_slot, filtered_mask] = 10.0
                            bg_logits = torch.zeros((num_slots, 1), dtype=torch.float32, device=device)
                            bg_logits[dom_slot, 0] = 10.0
                            full_probs[:, filtered_mask] = F.softmax(bg_logits, dim=0)
                    else:
                        v_probs = torch.empty((num_slots, 0), dtype=torch.float32, device=device)
                        full_probs = F.softmax(full_logits, dim=0)
                    out_voxel_probs.append(v_probs)
                    assert out_voxel_logits is not None
                    out_voxel_logits.append(v_logits)
                else:
                    comb_b = point_features_list[b]
                    if comb_b.shape[0] > 0:
                        p_embed = self._project_mask_features_fp32(
                            comb_b, voxel_info_list[b]["points"]
                        )
                        p_logits = self._compute_logits_fp32(slot_proj_f32[b], p_embed)
                        full_logits[:, valid_idx] = p_logits
                        valid_mask[valid_idx] = True
                        p_probs = F.softmax(p_logits, dim=0)
                        v_probs = _scatter_mean_by_index(
                            p_probs.transpose(0, 1), p2v, voxel_counts[b]
                        ).transpose(0, 1)
                    else:
                        v_probs = torch.empty((num_slots, 0), dtype=torch.float32, device=device)
                    out_voxel_probs.append(v_probs)
                    full_probs = F.softmax(full_logits, dim=0)

                out_logits.append(full_logits)
                out_probs.append(full_probs)
                out_valid.append(valid_mask)

        return SegPrediction(
            mask_logits=out_logits,
            pred_masks=out_probs,
            valid_masks=out_valid,
            voxel_points=voxel_pos_per_sample,
            voxel_pred_masks=out_voxel_probs,
            point_to_voxel=point_to_voxel_list,
            valid_point_idxes=valid_point_idxes_list,
            aux_voxel_logits=aux_voxel_logits,
            voxel_logits=out_voxel_logits,
        )
