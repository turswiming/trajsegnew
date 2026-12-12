"""Mask3D-style multi-scale Masked Cross-Attention Transformer decoder for 3D point clouds.

Core principles (Schult et al., Mask3D / Cheng et al., Mask2Former):
1. Multi-scale coarse-to-fine sparse feature pyramid (1/16 -> 1/8 -> 1/4 -> 1/2) instead of
   attending directly to 25k full-res 1/1 tokens (faster, lower VRAM, stronger spatial hierarchy).
2. Deterministic 3D Fourier Positional Encoding covering scene scale (102m) down to voxel scale (0.2m).
3. Spatially anchored Farthest Point Sampling (FPS) query initialization + 1 global scene query
   (permutation-equivariant across foreground anchors, 100% deterministic for exact batch isolation).
4. Shift-invariant Masked Cross-Attention computed from previous layer's full-res softmax partition
   max-pooled onto each coarse scale (preserves small cars across 16x downsampling, NaN-proof fallback).
5. Intermediate auxiliary full-res voxel mask logits for optional deep supervision.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class FourierPositionalEncoding3D(nn.Module):
    """Multi-band sinusoidal 3D positional encoding mapped to `embed_dim`."""

    def __init__(
        self,
        embed_dim: int,
        point_cloud_range: Sequence[float],
        num_bands: int = 6,
    ) -> None:
        super().__init__()
        self.num_bands = int(num_bands)
        pc_min = torch.tensor(point_cloud_range[:3], dtype=torch.float32)
        pc_max = torch.tensor(point_cloud_range[3:6], dtype=torch.float32)
        pc_span = (pc_max - pc_min).clamp_min(1e-3)
        freqs = (2.0 ** torch.arange(self.num_bands, dtype=torch.float32)) * math.pi

        self.register_buffer("pc_min", pc_min, persistent=False)
        self.register_buffer("pc_span", pc_span, persistent=False)
        self.register_buffer("freqs", freqs, persistent=False)

        raw_dim = 3 * (1 + 2 * self.num_bands)
        self.proj = nn.Sequential(
            nn.Linear(raw_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, xyz: Tensor) -> Tensor:
        """Encode `[..., 3]` metric coordinates into `[..., embed_dim]`."""
        orig_dtype = xyz.dtype
        xyz_f32 = xyz.float()
        # Normalize to [-1, 1] using point_cloud_range
        norm = 2.0 * (xyz_f32 - self.pc_min) / self.pc_span - 1.0
        norm = norm.clamp(-1.5, 1.5)
        angles = norm.unsqueeze(-1) * self.freqs  # [..., 3, num_bands]
        sin_feat = torch.sin(angles).reshape(*norm.shape[:-1], 3 * self.num_bands)
        cos_feat = torch.cos(angles).reshape(*norm.shape[:-1], 3 * self.num_bands)
        encoded = torch.cat([norm, sin_feat, cos_feat], dim=-1)
        return self.proj(encoded.to(dtype=orig_dtype))


@torch.no_grad()
def farthest_point_sample_deterministic(xyz: Tensor, k: int) -> Tensor:
    """Deterministic GPU Farthest Point Sampling returning `[min(N, k)]` indices (or padded to `k`).

    Starts from the point closest to the ego origin `(0, 0, 0)` so selection is strictly
    deterministic and invariant to batch padding or permutation.
    """
    n_pts = int(xyz.shape[0])
    device = xyz.device
    if n_pts == 0 or k <= 0:
        return torch.empty((0,), dtype=torch.long, device=device)
    if n_pts <= k:
        # Take all points, then cycle deterministically to reach k anchors
        base = torch.arange(n_pts, dtype=torch.long, device=device)
        if n_pts == k:
            return base
        return base[torch.arange(k, dtype=torch.long, device=device) % n_pts]

    pts = xyz.float()
    selected = torch.empty((k,), dtype=torch.long, device=device)
    start_idx = pts.pow(2).sum(dim=-1).argmin()
    selected[0] = start_idx

    diff0 = pts - pts[start_idx].unsqueeze(0)
    min_dist = diff0.pow(2).sum(dim=-1)
    min_dist[start_idx] = -1.0

    for i in range(1, k):
        next_idx = min_dist.argmax()
        selected[i] = next_idx
        diff = pts - pts[next_idx].unsqueeze(0)
        dist = diff.pow(2).sum(dim=-1)
        min_dist = torch.minimum(min_dist, dist)
        min_dist[next_idx] = -1.0

    return selected


def _pack_voxel_keys(coors_bxyz: Tensor, spatial_shape: Sequence[int]) -> Tensor:
    """Pack `[M, 4]` int32 `(b, x, y, z)` coordinates into unique int64 keys."""
    sx = int(spatial_shape[0]) + 2
    sy = int(spatial_shape[1]) + 2
    sz = int(spatial_shape[2]) + 2
    b = coors_bxyz[:, 0].to(torch.int64)
    x = coors_bxyz[:, 1].to(torch.int64)
    y = coors_bxyz[:, 2].to(torch.int64)
    z = coors_bxyz[:, 3].to(torch.int64)
    return ((b * sx + x) * sy + y) * sz + z


def _build_full_to_coarse_map(
    full_coors_bxyz: Tensor,
    coarse_coors_bxyz: Tensor,
    stride: int,
    full_spatial_shape: Sequence[int],
) -> Tensor:
    """Map each full-res voxel to its matching coarse-scale index, or `-1` if dropped at odd border."""
    n_full = int(full_coors_bxyz.shape[0])
    n_coarse = int(coarse_coors_bxyz.shape[0])
    device = full_coors_bxyz.device
    if n_full == 0 or n_coarse == 0:
        return torch.full((n_full,), -1, dtype=torch.long, device=device)

    coarse_shape = [max(1, (int(s) + stride - 1) // stride + 1) for s in full_spatial_shape]
    coarse_keys = _pack_voxel_keys(coarse_coors_bxyz, coarse_shape)
    sort_order = torch.argsort(coarse_keys)
    sorted_keys = coarse_keys[sort_order]

    mapped_full = full_coors_bxyz.clone()
    if stride > 1:
        mapped_full[:, 1:] = torch.div(mapped_full[:, 1:], stride, rounding_mode="floor")
    full_keys = _pack_voxel_keys(mapped_full, coarse_shape)

    pos = torch.searchsorted(sorted_keys, full_keys).clamp(max=n_coarse - 1)
    matched = sorted_keys[pos] == full_keys
    coarse_idx = torch.where(
        matched,
        sort_order[pos],
        torch.full((n_full,), -1, dtype=torch.long, device=device),
    )
    return coarse_idx


class Mask3DDecoderLayer(nn.Module):
    """Pre-norm Masked Cross-Attention -> Positional Self-Attention -> FFN decoder layer."""

    def __init__(
        self,
        embed_dim: int = 256,
        n_head: int = 8,
        hidden_dim: int = 512,
    ) -> None:
        super().__init__()
        self.n_head = int(n_head)
        self.norm_cross = nn.LayerNorm(embed_dim)
        self.norm_self = nn.LayerNorm(embed_dim)
        self.norm_ffn = nn.LayerNorm(embed_dim)

        self.cross_attn = nn.MultiheadAttention(embed_dim, n_head, batch_first=True)
        self.self_attn = nn.MultiheadAttention(embed_dim, n_head, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(
        self,
        q_content: Tensor,
        q_pos: Tensor,
        kv_feats: Tensor,
        kv_pos: Tensor,
        valid_tok: Tensor,
        region_keep: Tensor | None = None,
    ) -> Tensor:
        """
        Args:
            q_content: `[B, K, D]` query content features.
            q_pos: `[B, K, D]` query 3D positional encoding.
            kv_feats: `[B, N_s, D]` projected scale features.
            kv_pos: `[B, N_s, D]` scale 3D positional encoding.
            valid_tok: `[B, N_s]` bool (`True` = real voxel, `False` = pad).
            region_keep: Optional `[B, K, N_s]` bool (`True` = inside query's predicted mask).
        """
        bsz, n_q, _ = q_content.shape
        n_tok = kv_feats.shape[1]

        if region_keep is not None:
            keep = region_keep & valid_tok.unsqueeze(1)  # [B, K, N_s]
            empty_q = ~keep.any(dim=-1, keepdim=True)
            keep = torch.where(empty_q, valid_tok.unsqueeze(1).expand(-1, n_q, -1), keep)
        else:
            keep = valid_tok.unsqueeze(1).expand(-1, n_q, -1)

        # Guarantee at least token 0 is unmasked if an entire sample is empty (avoids NaN softmax)
        empty_row = ~keep.any(dim=-1)  # [B, K]
        if n_tok > 0:
            keep = keep.clone()
            keep[:, :, 0] = keep[:, :, 0] | empty_row

        # MultiheadAttention expects 3D bool mask `[B * n_head, K, N_s]` where True = ignore
        attn_mask = (~keep).unsqueeze(1).expand(bsz, self.n_head, n_q, n_tok).reshape(
            bsz * self.n_head, n_q, n_tok
        )

        q = self.norm_cross(q_content) + q_pos
        k = kv_feats + kv_pos
        cross_out, _ = self.cross_attn(
            query=q,
            key=k,
            value=kv_feats,
            attn_mask=attn_mask,
            need_weights=False,
        )
        q_content = q_content + cross_out

        q_norm = self.norm_self(q_content)
        qs = q_norm + q_pos
        self_out, _ = self.self_attn(query=qs, key=qs, value=q_norm, need_weights=False)
        q_content = q_content + self_out

        q_content = q_content + self.ffn(self.norm_ffn(q_content))
        return q_content


class Mask3DHead(nn.Module):
    """Multi-scale Masked Cross-Attention 3D instance decoder (Mask3D paradigm)."""

    def __init__(
        self,
        n_slot: int,
        scale_channels: Sequence[int],
        voxel_size: Sequence[float],
        point_cloud_range: Sequence[float],
        spatial_shape: Sequence[int],
        n_transformer_layer: int = 8,
        transformer_embed_dim: int = 256,
        transformer_n_head: int = 8,
        transformer_hidden_dim: int = 512,
        query_init: str = "fps",
        masked_attention: bool = True,
    ) -> None:
        super().__init__()
        if query_init not in {"fps", "learned"}:
            raise ValueError(f"Unknown query_init '{query_init}'. Expected 'fps' or 'learned'.")
        self.n_slot = int(n_slot)
        self.num_scales = len(scale_channels)
        self.n_transformer_layer = int(n_transformer_layer)
        self.embed_dim = int(transformer_embed_dim)
        self.query_init = query_init
        self.masked_attention = bool(masked_attention)
        self.spatial_shape = tuple(int(s) for s in spatial_shape)

        self.register_buffer(
            "voxel_size_buf",
            torch.tensor(voxel_size, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "pc_min_buf",
            torch.tensor(point_cloud_range[:3], dtype=torch.float32),
            persistent=False,
        )

        self.pos_enc = FourierPositionalEncoding3D(
            embed_dim=self.embed_dim,
            point_cloud_range=point_cloud_range,
            num_bands=6,
        )

        self.scale_projs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(int(ch), self.embed_dim),
                    nn.LayerNorm(self.embed_dim),
                )
                for ch in scale_channels
            ]
        )

        if self.query_init == "fps":
            # Slot 0: dedicated global scene/background query (zero spatial anchor bias)
            # Slots 1..K-1: spatially anchored FPS queries sharing a learned foreground content prior
            self.global_query = nn.Parameter(torch.randn(1, 1, self.embed_dim) * 0.02)
            self.fg_query_prior = nn.Parameter(torch.randn(1, 1, self.embed_dim) * 0.02)
            self.learned_queries: nn.Embedding | None = None
            self.learned_query_pos: nn.Embedding | None = None
        else:
            # Mask2Former / MaskPLS outdoor LiDAR default: normal-init diverse queries + learned pos
            self.global_query = None
            self.fg_query_prior = None
            self.learned_queries = nn.Embedding(self.n_slot, self.embed_dim)
            self.learned_query_pos = nn.Embedding(self.n_slot, self.embed_dim)

        self.layers = nn.ModuleList(
            [
                Mask3DDecoderLayer(
                    embed_dim=self.embed_dim,
                    n_head=transformer_n_head,
                    hidden_dim=transformer_hidden_dim,
                )
                for _ in range(self.n_transformer_layer)
            ]
        )
        self.final_norm = nn.LayerNorm(self.embed_dim)

    def _coords_to_metric_xyz(self, coors_bxyz: Tensor, stride: int) -> Tensor:
        """Convert integer sparse voxel indices `[M, 4]` to real-world metric centers `[M, 3]`."""
        return (coors_bxyz[:, 1:4].float() + 0.5) * (self.voxel_size_buf * float(stride)) + self.pc_min_buf

    def _prepare_scale(
        self,
        scale_idx: int,
        feats: Tensor,
        coors_bxyz: Tensor,
        stride: int,
        batch_size: int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, list[int]]:
        """Project sparse scale features + positions and pad into `[B, max_V_s, D]` tensors."""
        device = feats.device
        proj_feats = self.scale_projs[scale_idx](feats)  # [V_total, D]
        xyz = self._coords_to_metric_xyz(coors_bxyz, stride)  # [V_total, 3]
        pos_enc = self.pos_enc(xyz).to(dtype=proj_feats.dtype)

        batch_ids = coors_bxyz[:, 0].to(torch.long)
        per_sample_idx = [
            torch.nonzero(batch_ids == b, as_tuple=False).squeeze(-1) for b in range(batch_size)
        ]
        counts = [int(idx.numel()) for idx in per_sample_idx]
        max_n = max(counts, default=0)
        if max_n == 0:
            max_n = 1  # Safe dummy slot masked by valid_tok=False

        padded_feats = torch.zeros((batch_size, max_n, self.embed_dim), dtype=proj_feats.dtype, device=device)
        padded_pos = torch.zeros((batch_size, max_n, self.embed_dim), dtype=proj_feats.dtype, device=device)
        padded_xyz = torch.zeros((batch_size, max_n, 3), dtype=torch.float32, device=device)
        valid_tok = torch.zeros((batch_size, max_n), dtype=torch.bool, device=device)

        flat_to_local = torch.zeros((feats.shape[0],), dtype=torch.long, device=device)
        for b, idx in enumerate(per_sample_idx):
            n_b = counts[b]
            if n_b > 0:
                padded_feats[b, :n_b] = proj_feats[idx]
                padded_pos[b, :n_b] = pos_enc[idx]
                padded_xyz[b, :n_b] = xyz[idx]
                valid_tok[b, :n_b] = True
                flat_to_local[idx] = torch.arange(n_b, dtype=torch.long, device=device)

        return padded_feats, padded_pos, padded_xyz, valid_tok, batch_ids, flat_to_local, counts

    def _init_queries(
        self,
        anchor_feats: Tensor,
        anchor_pos: Tensor,
        anchor_xyz: Tensor,
        anchor_counts: list[int],
    ) -> tuple[Tensor, Tensor]:
        """Initialize `[B, K, D]` query content and `[B, K, D]` query 3D positional encoding."""
        bsz = anchor_feats.shape[0]
        device = anchor_feats.device
        dtype = anchor_feats.dtype

        if self.query_init == "learned":
            assert self.learned_queries is not None and self.learned_query_pos is not None
            slot_ids = torch.arange(self.n_slot, device=device).unsqueeze(0).expand(bsz, -1)
            return self.learned_queries(slot_ids).to(dtype), self.learned_query_pos(slot_ids).to(dtype)

        assert self.global_query is not None and self.fg_query_prior is not None
        q_content = torch.zeros((bsz, self.n_slot, self.embed_dim), dtype=dtype, device=device)
        q_pos = torch.zeros((bsz, self.n_slot, self.embed_dim), dtype=dtype, device=device)

        # Slot 0: global scene/background query (no localized spatial bias)
        q_content[:, 0:1, :] = self.global_query.to(dtype).expand(bsz, 1, -1)

        n_fg = self.n_slot - 1
        if n_fg > 0:
            fg_prior = self.fg_query_prior.to(dtype)
            for b in range(bsz):
                n_b = anchor_counts[b]
                if n_b > 0:
                    fps_idx = farthest_point_sample_deterministic(anchor_xyz[b, :n_b], n_fg)
                    q_content[b, 1:, :] = anchor_feats[b, fps_idx, :] + fg_prior[0]
                    q_pos[b, 1:, :] = anchor_pos[b, fps_idx, :]
                else:
                    q_content[b, 1:, :] = fg_prior[0].expand(n_fg, -1)
        return q_content, q_pos

    @torch.no_grad()
    def _pool_full_probs_to_scale_keep(
        self,
        full_v_probs_cat: Tensor,
        full_to_flat_safe: Tensor,
        n_coarse_total: int,
        coarse_batch_ids: Tensor,
        coarse_local_pos: Tensor,
        batch_size: int,
        max_n_scale: int,
    ) -> Tensor:
        """Fully vectorized zero-sync GPU max-pool of `[K, V_full_total]` probs -> `[B, K, max_N_s]` keep mask."""
        device = full_v_probs_cat.device
        keep = torch.zeros((batch_size, self.n_slot, max_n_scale), dtype=torch.bool, device=device)
        if full_v_probs_cat.shape[1] == 0 or n_coarse_total == 0:
            return keep

        threshold = 1.0 / (2.0 * float(self.n_slot))
        # Extra dummy column `n_coarse_total` absorbs dropped odd-boundary voxels (-1 -> n_coarse_total)
        coarse_max = torch.zeros(
            (self.n_slot, n_coarse_total + 1), dtype=full_v_probs_cat.dtype, device=device
        )
        idx = full_to_flat_safe.unsqueeze(0).expand(self.n_slot, -1)
        coarse_max.scatter_reduce_(1, idx, full_v_probs_cat, reduce="amax", include_self=False)
        coarse_keep = coarse_max[:, :n_coarse_total] >= threshold  # [K, V_s_total]
        keep[coarse_batch_ids, :, coarse_local_pos] = coarse_keep.transpose(0, 1)
        return keep

    def forward(
        self,
        scales: list[tuple[Tensor, Tensor, int]],
        full_coors_bxyz: Tensor,
        voxel_pos_per_sample: list[Tensor],
        voxel_counts: list[int],
        batch_size: int,
        predict_voxel_logits_fn: Callable[[Tensor], list[Tensor]],
    ) -> tuple[Tensor, list[list[Tensor]], list[Tensor]]:
        """Run multi-scale Masked Cross-Attention decoding with dynamic 3D centroid query anchoring.

        Args:
            scales: Coarse-to-fine list of `(feats, coors_bxyz, stride)` from backbone.
            full_coors_bxyz: `[V_full_total, 4]` int32 full-res coordinates.
            voxel_pos_per_sample: Per-sample `[V_b, 3]` metric voxel coordinates for centroid updates.
            voxel_counts: Per-sample full-res voxel counts `len == batch_size`.
            batch_size: Number of scenes in batch.
            predict_voxel_logits_fn: Maps normalized queries `[B, K, D]` -> per-sample FP32 `[K, V_b]` logits.

        Returns:
            final_queries: `[B, K, D]` normalized final query embeddings.
            aux_voxel_logits: `[L-1][B]` intermediate `[K, V_b]` logits (only populated in train mode).
            final_voxel_logits: `[B]` final `[K, V_b]` FP32 voxel logits.
        """
        del voxel_counts
        prepared_scales = []
        pool_meta: list[tuple[Tensor, int, Tensor, Tensor]] = []

        for s_idx, (s_feats, s_coors, stride) in enumerate(scales):
            p_feats, p_pos, p_xyz, valid_tok, b_ids, local_pos, counts = self._prepare_scale(
                s_idx, s_feats, s_coors, stride, batch_size
            )
            prepared_scales.append((p_feats, p_pos, p_xyz, valid_tok, counts, stride))

            if self.masked_attention:
                n_coarse = int(s_feats.shape[0])
                full_to_flat = _build_full_to_coarse_map(
                    full_coors_bxyz, s_coors, stride, self.spatial_shape
                )
                full_to_flat_safe = torch.where(
                    full_to_flat >= 0,
                    full_to_flat,
                    torch.full_like(full_to_flat, n_coarse),
                )
                pool_meta.append((full_to_flat_safe, n_coarse, b_ids, local_pos))

        # Choose FPS anchor scale (only used if query_init == "fps"): finest scale with stride >= 8
        anchor_s_idx = 0
        for s_idx, (_, _, _, _, _, stride) in enumerate(prepared_scales):
            if stride >= 8:
                anchor_s_idx = s_idx
        a_feats, a_pos, a_xyz, _, a_counts, _ = prepared_scales[anchor_s_idx]

        q_content, base_q_pos = self._init_queries(a_feats, a_pos, a_xyz, a_counts)
        q_pos = base_q_pos

        aux_voxel_logits: list[list[Tensor]] = []
        prev_v_probs_cat: Tensor | None = None
        num_layers = self.n_transformer_layer

        for l_idx, layer in enumerate(self.layers):
            # Align cycle so the final layer ALWAYS attends to the finest pyramid scale
            s_idx = (l_idx - num_layers) % self.num_scales
            kv_feats, kv_pos, _, valid_tok, _, _ = prepared_scales[s_idx]

            region_keep: Tensor | None = None
            if self.masked_attention and prev_v_probs_cat is not None:
                f2f_safe, n_coarse, b_ids, loc_pos = pool_meta[s_idx]
                region_keep = self._pool_full_probs_to_scale_keep(
                    prev_v_probs_cat,
                    f2f_safe,
                    n_coarse,
                    b_ids,
                    loc_pos,
                    batch_size,
                    kv_feats.shape[1],
                )

            q_content = layer(
                q_content=q_content,
                q_pos=q_pos,
                kv_feats=kv_feats,
                kv_pos=kv_pos,
                valid_tok=valid_tok,
                region_keep=region_keep,
            )

            is_last = l_idx == num_layers - 1
            if is_last:
                final_queries = self.final_norm(q_content)
                final_voxel_logits = predict_voxel_logits_fn(final_queries)
            else:
                q_mid = self.final_norm(q_content)
                if self.training:
                    mid_logits = predict_voxel_logits_fn(q_mid)
                    aux_voxel_logits.append(mid_logits)
                    mid_probs_list = [F.softmax(lg, dim=0) for lg in mid_logits]
                    if self.masked_attention:
                        prev_v_probs_cat = torch.cat([p.detach() for p in mid_probs_list], dim=1)
                else:
                    with torch.no_grad():
                        mid_logits = predict_voxel_logits_fn(q_mid)
                        mid_probs_list = [F.softmax(lg, dim=0) for lg in mid_logits]
                        if self.masked_attention:
                            prev_v_probs_cat = torch.cat(mid_probs_list, dim=1)

                # Dynamic 3D mass-centroid positional update (DAB-DETR / Mask-DINO geometry):
                # detach centers to prevent exploding Jacobians through stacked softmax->Fourier loops.
                with torch.no_grad():
                    centers = torch.zeros(
                        (batch_size, self.n_slot, 3), dtype=torch.float32, device=q_content.device
                    )
                    for b in range(batch_size):
                        vp = mid_probs_list[b].detach()  # [K, V_b]
                        vxyz = voxel_pos_per_sample[b].float()  # [V_b, 3]
                        if vp.shape[1] > 0:
                            mass = vp.sum(dim=1, keepdim=True).clamp_min(1e-4)  # [K, 1]
                            centers[b] = (vp @ vxyz) / mass
                q_pos = base_q_pos + self.pos_enc(centers).to(dtype=base_q_pos.dtype)

        return final_queries, aux_voxel_logits, final_voxel_logits
