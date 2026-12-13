"""Point Transformer v3 (PTv3, CVPR 2024) sparse 3D backbone in pure PyTorch + spconv + Flash SDPA.

Faithful to Wu et al., "Point Transformer V3: Simpler, Faster, Stronger" (Pointcept):
1. True 3D Hilbert + Z-order (Morton) space-filling serialization cycling all 4 official orders:
   `z`, `z-trans`, `hilbert`, `hilbert-trans` (eliminates Z-order boundary jumps across cars).
2. xCPE (enhanced Conditional Positional Encoding) via `spconv.SubMConv3d(kernel_size=3)` + Linear
   + safe BatchNorm1d residual (with single-voxel running-stats guard).
3. Patchified Serialized Self-Attention (`patch_size=1024`) using PyTorch native Flash SDPA with
   strict per-scene patch isolation (zero cross-scene leakage, exact `out_alone == out_batch`).
4. Stochastic Depth (`DropPath`) + exact grid `SerializedPooling` / `SerializedUnpooling`
   preserving input active-voxel ordering on `y4` and emitting `(y1:1/8, y2:1/4, y3:1/2)`.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .minkunet import HAS_SPCONV, spconv


def _part1by2(n: Tensor) -> Tensor:
    """Interleave 21-bit non-negative integers with two zero bits between each bit (fits int64)."""
    n = n.to(torch.int64) & 0x1FFFFF
    n = (n | (n << 32)) & 0x001F00000000FFFF
    n = (n | (n << 16)) & 0x001F0000FF0000FF
    n = (n | (n << 8)) & 0x100F00F00F00F00F
    n = (n | (n << 4)) & 0x10C30C30C30C30C3
    n = (n | (n << 2)) & 0x1249249249249249
    return n


def _hilbert_xyz_to_code(x: Tensor, y: Tensor, z: Tensor, num_bits: int = 10) -> Tensor:
    """Exact Skilling (2004) 3D Hilbert curve index for non-negative `num_bits`-bit `(x, y, z)`.

    Vectorized pure-PyTorch bit transform guaranteeing a strict bijection on `[0, 2^num_bits)^3`
    where every consecutive pair `(h, h+1)` has Manhattan distance `|dx| + |dy| + |dz| == 1`.
    """
    mask = (1 << num_bits) - 1
    x0 = x.to(torch.int64) & mask
    x1 = y.to(torch.int64) & mask
    x2 = z.to(torch.int64) & mask

    # Step 1: Inverse undo (Axes -> Hilbert transpose)
    for b in range(num_bits - 1, -1, -1):
        q = 1 << b
        p = q - 1

        # Axis 0: invert if bit q is set
        m0 = (x0 & q) != 0
        x0 = torch.where(m0, x0 ^ p, x0)

        # Axis 1: invert x0 if bit q set on x1, else swap low bits of x0 & x1
        m1 = (x1 & q) != 0
        t1 = (x0 ^ x1) & p
        x0 = torch.where(m1, x0 ^ p, x0 ^ t1)
        x1 = torch.where(m1, x1, x1 ^ t1)

        # Axis 2: invert x0 if bit q set on x2, else swap low bits of x0 & x2
        m2 = (x2 & q) != 0
        t2 = (x0 ^ x2) & p
        x0 = torch.where(m2, x0 ^ p, x0 ^ t2)
        x2 = torch.where(m2, x2, x2 ^ t2)

    # Step 2: Gray encode
    x1 = x1 ^ x0
    x2 = x2 ^ x1
    t = torch.zeros_like(x0)
    for b in range(num_bits - 1, 0, -1):
        q = 1 << b
        t = torch.where((x2 & q) != 0, t ^ (q - 1), t)
    x0 = x0 ^ t
    x1 = x1 ^ t
    x2 = x2 ^ t

    # Step 3: Bit-interleave transposed coordinates into 3*num_bits Hilbert index
    return (_part1by2(x0) << 2) | (_part1by2(x1) << 1) | _part1by2(x2)


def hilbert_encode_3d(coors_bxyz: Tensor, transpose_xy: bool = False, num_bits: int = 10) -> Tensor:
    """Compute per-batch-isolated 64-bit 3D Hilbert sort key for `[V, 4]` int32 `(b, x, y, z)`."""
    b = coors_bxyz[:, 0].to(torch.int64)
    x = coors_bxyz[:, 1].to(torch.int64).clamp_min(0)
    y = coors_bxyz[:, 2].to(torch.int64).clamp_min(0)
    z = coors_bxyz[:, 3].to(torch.int64).clamp_min(0)
    if transpose_xy:
        code = _hilbert_xyz_to_code(y, x, z, num_bits=num_bits)
    else:
        code = _hilbert_xyz_to_code(x, y, z, num_bits=num_bits)
    return (b << 32) | (code & 0xFFFFFFFF)


def morton_encode_3d(coors_bxyz: Tensor, order_id: int) -> Tensor:
    """Compute per-batch-isolated 64-bit space-filling sort key for `[V, 4]` `(b, x, y, z)`.

    Cycles the 4 official Pointcept PTv3 space-filling curve orders (`order_id % 4`):
      0: z              (Morton x, y, z)
      1: z-trans        (Morton y, x, z)
      2: hilbert        (True 3D Hilbert x, y, z)
      3: hilbert-trans  (True 3D Hilbert y, x, z)
    """
    mode = order_id % 4
    if mode == 2:
        return hilbert_encode_3d(coors_bxyz, transpose_xy=False)
    if mode == 3:
        return hilbert_encode_3d(coors_bxyz, transpose_xy=True)

    b = coors_bxyz[:, 0].to(torch.int64)
    x = coors_bxyz[:, 1].to(torch.int64).clamp_min(0)
    y = coors_bxyz[:, 2].to(torch.int64).clamp_min(0)
    z = coors_bxyz[:, 3].to(torch.int64).clamp_min(0)
    if mode == 0:
        code = (_part1by2(x) << 2) | (_part1by2(y) << 1) | _part1by2(z)
    else:
        code = (_part1by2(y) << 2) | (_part1by2(x) << 1) | _part1by2(z)
    return (b << 32) | (code & 0xFFFFFFFF)


def _choose_num_heads(channels: int) -> int:
    """Select FlashAttention-friendly head count (`head_dim=32` preferred, else `16`, else `1`)."""
    if channels >= 64 and channels % 32 == 0:
        return channels // 32
    if channels >= 16 and channels % 16 == 0:
        return channels // 16
    return 1


class SafeBatchNorm1d(nn.BatchNorm1d):
    """BatchNorm1d that safely falls back to running stats when `N <= 1` in train mode."""

    def forward(self, input: Tensor) -> Tensor:
        if self.training and input.shape[0] <= 1:
            return F.batch_norm(
                input,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                training=False,
                momentum=self.momentum,
                eps=self.eps,
            )
        return super().forward(input)


class DropPath(nn.Module):
    """Stochastic Depth per-token / per-sample residual drop (identity during eval)."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: Tensor) -> Tensor:
        if self.drop_prob <= 0.0 or not self.training or x.shape[0] == 0:
            return x
        keep_prob = 1.0 - self.drop_prob
        mask = torch.empty((x.shape[0], 1), dtype=x.dtype, device=x.device).bernoulli_(keep_prob)
        return x * (mask / keep_prob)


def _precompute_stage_serialization(
    coors_bxyz: Tensor,
    batch_size: int,
    patch_size: int,
    num_orders: int = 4,
) -> list[dict[str, Tensor | int]]:
    """Precompute per-order sort/inverse permutations and zero-leakage full/tail patch metadata."""
    n_vox = int(coors_bxyz.shape[0])
    device = coors_bxyz.device
    batch_ids = coors_bxyz[:, 0].to(torch.long)
    counts = torch.bincount(batch_ids, minlength=batch_size).tolist()

    full_src_chunks: list[Tensor] = []
    tail_src_list: list[Tensor] = []
    tail_lens: list[int] = []

    offset = 0
    for c in counts:
        n_full = (c // patch_size) * patch_size
        if n_full > 0:
            full_src_chunks.append(
                torch.arange(offset, offset + n_full, dtype=torch.long, device=device)
            )
        rem = c - n_full
        if rem > 0:
            tail_src_list.append(
                torch.arange(offset + n_full, offset + c, dtype=torch.long, device=device)
            )
            tail_lens.append(rem)
        offset += c

    full_sorted_idx = (
        torch.cat(full_src_chunks, dim=0)
        if full_src_chunks
        else torch.empty((0,), dtype=torch.long, device=device)
    )
    num_full_patches = int(full_sorted_idx.numel()) // patch_size

    if tail_lens:
        max_tail = max(tail_lens)
        tail_pad_len = ((max_tail + 7) // 8) * 8
        n_tails = len(tail_lens)
        tail_sorted_idx = torch.zeros((n_tails, tail_pad_len), dtype=torch.long, device=device)
        tail_valid = torch.zeros((n_tails, tail_pad_len), dtype=torch.bool, device=device)
        for i, (idx_t, l_t) in enumerate(zip(tail_src_list, tail_lens, strict=True)):
            tail_sorted_idx[i, :l_t] = idx_t
            tail_valid[i, :l_t] = True
    else:
        tail_pad_len = 0
        tail_sorted_idx = torch.empty((0, 0), dtype=torch.long, device=device)
        tail_valid = torch.empty((0, 0), dtype=torch.bool, device=device)

    orders: list[dict[str, Tensor | int]] = []
    for order_id in range(num_orders):
        if n_vox == 0:
            sort_idx = torch.empty((0,), dtype=torch.long, device=device)
            inv_idx = torch.empty((0,), dtype=torch.long, device=device)
        else:
            keys = morton_encode_3d(coors_bxyz, order_id)
            sort_idx = torch.argsort(keys, stable=True)
            inv_idx = torch.empty_like(sort_idx)
            inv_idx[sort_idx] = torch.arange(n_vox, dtype=torch.long, device=device)
        orders.append(
            {
                "sort_idx": sort_idx,
                "inv_idx": inv_idx,
                "full_sorted_idx": full_sorted_idx,
                "num_full_patches": num_full_patches,
                "tail_sorted_idx": tail_sorted_idx,
                "tail_valid": tail_valid,
                "tail_pad_len": tail_pad_len,
            }
        )
    return orders


class SerializedAttention(nn.Module):
    """PTv3 patchified Flash Self-Attention with strict per-scene boundary isolation."""

    def __init__(self, channels: int, num_heads: int, patch_size: int = 1024) -> None:
        super().__init__()
        self.channels = int(channels)
        self.num_heads = int(num_heads)
        self.head_dim = self.channels // self.num_heads
        self.patch_size = int(patch_size)

        self.qkv = nn.Linear(channels, channels * 3, bias=True)
        self.proj = nn.Linear(channels, channels, bias=True)

    def forward(self, x: Tensor, order_meta: dict[str, Tensor | int]) -> Tensor:
        n_vox, ch = x.shape
        if n_vox == 0:
            return x

        sort_idx = order_meta["sort_idx"]
        inv_idx = order_meta["inv_idx"]
        full_sorted_idx = order_meta["full_sorted_idx"]
        num_full_patches = int(order_meta["num_full_patches"])
        tail_sorted_idx = order_meta["tail_sorted_idx"]
        tail_valid = order_meta["tail_valid"]
        tail_pad_len = int(order_meta["tail_pad_len"])
        assert isinstance(sort_idx, Tensor) and isinstance(inv_idx, Tensor)
        assert isinstance(full_sorted_idx, Tensor) and isinstance(tail_sorted_idx, Tensor)
        assert isinstance(tail_valid, Tensor)

        x_sorted = x[sort_idx]  # [V, C]
        qkv = self.qkv(x_sorted).reshape(n_vox, 3, self.num_heads, self.head_dim)
        out_sorted = torch.zeros((n_vox, ch), dtype=qkv.dtype, device=x.device)

        # 1. Full patches (~95% of tokens): pure unmasked FlashAttention-2
        if num_full_patches > 0:
            qkv_full = qkv[full_sorted_idx].reshape(
                num_full_patches, self.patch_size, 3, self.num_heads, self.head_dim
            )
            q_f = qkv_full[:, :, 0].transpose(1, 2)  # [M, H, P, Dh]
            k_f = qkv_full[:, :, 1].transpose(1, 2)
            v_f = qkv_full[:, :, 2].transpose(1, 2)
            attn_f = F.scaled_dot_product_attention(q_f, k_f, v_f)
            out_sorted[full_sorted_idx] = (
                attn_f.transpose(1, 2).reshape(num_full_patches * self.patch_size, ch)
            )

        # 2. Tail patches (<= 1 per scene): strictly key-masked to avoid cross-scene/pad leakage
        if tail_pad_len > 0:
            n_tails = tail_sorted_idx.shape[0]
            qkv_tail = qkv[tail_sorted_idx]  # [T, P_tail, 3, H, Dh]
            q_t = qkv_tail[:, :, 0].transpose(1, 2)
            k_t = qkv_tail[:, :, 1].transpose(1, 2)
            v_t = qkv_tail[:, :, 2].transpose(1, 2)
            attn_mask = tail_valid[:, None, None, :].expand(n_tails, 1, tail_pad_len, tail_pad_len)
            attn_t = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_mask)
            attn_t = attn_t.transpose(1, 2).reshape(n_tails, tail_pad_len, ch)
            out_sorted[tail_sorted_idx[tail_valid]] = attn_t[tail_valid]

        return self.proj(out_sorted[inv_idx])


class PTv3Block(nn.Module):
    """PTv3 Transformer block: xCPE (SubMConv3d + BN) -> Serialized Flash Attention -> FFN + DropPath."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        patch_size: int = 1024,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.0,
        indice_key: str = "ptv3_s0",
        use_spconv: bool = True,
    ) -> None:
        super().__init__()
        self.use_spconv = bool(use_spconv and HAS_SPCONV and spconv is not None)
        if self.use_spconv:
            self.cpe_conv: nn.Module = spconv.SubMConv3d(
                channels,
                channels,
                kernel_size=3,
                bias=True,
                indice_key=indice_key,
                algo=spconv.ConvAlgo.Native,
            )
            self.cpe_proj = nn.Linear(channels, channels)
            self.cpe_norm: nn.Module = SafeBatchNorm1d(channels)
        else:
            self.cpe_conv = nn.Linear(channels, channels)
            self.cpe_proj = nn.Identity()
            self.cpe_norm = nn.LayerNorm(channels)

        self.norm1 = nn.LayerNorm(channels)
        self.attn = SerializedAttention(channels, num_heads, patch_size=patch_size)
        self.drop_path = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(channels)
        hidden = int(round(channels * mlp_ratio))
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, channels),
        )

    def forward(
        self,
        feats: Tensor,
        sp_template,
        order_meta: dict[str, Tensor | int],
    ) -> tuple[Tensor, object]:
        if feats.shape[0] == 0:
            return feats, sp_template

        # 1. xCPE conditional positional encoding residual (reuses spconv rulebook via sp_template)
        if self.use_spconv:
            cpe_in = sp_template.replace_feature(feats.contiguous())
            cpe_sp = self.cpe_conv(cpe_in)
            sp_template = cpe_sp
            feats = feats + self.cpe_norm(self.cpe_proj(cpe_sp.features))
        else:
            feats = feats + self.cpe_norm(self.cpe_conv(feats))

        # 2. Serialized Flash Self-Attention
        feats = feats + self.drop_path(self.attn(self.norm1(feats), order_meta))

        # 3. Pre-norm FFN
        feats = feats + self.drop_path(self.mlp(self.norm2(feats)))
        return feats, sp_template


class GridPooling(nn.Module):
    """Exact PTv3 stride-2 voxel grid downsampling via Linear + scatter max-pool + BN."""

    def __init__(self, in_channels: int, out_channels: int, use_bn: bool = True) -> None:
        super().__init__()
        self.proj = nn.Linear(in_channels, out_channels, bias=False)
        self.norm: nn.Module = (
            SafeBatchNorm1d(out_channels) if use_bn else nn.LayerNorm(out_channels)
        )
        self.act = nn.GELU()

    def forward(
        self,
        feats: Tensor,
        coors_bxyz: Tensor,
        spatial_shape: Sequence[int],
    ) -> tuple[Tensor, Tensor, Tensor, list[int]]:
        next_shape = [max(1, (int(s) + 1) // 2) for s in spatial_shape]
        if feats.shape[0] == 0:
            return (
                feats.new_empty((0, self.proj.out_features)),
                coors_bxyz.new_empty((0, 4)),
                torch.empty((0,), dtype=torch.long, device=feats.device),
                next_shape,
            )

        down_coors = coors_bxyz.clone()
        down_coors[:, 1:] = torch.div(down_coors[:, 1:], 2, rounding_mode="floor")

        sx = next_shape[0] + 2
        sy = next_shape[1] + 2
        sz = next_shape[2] + 2
        keys = (
            (down_coors[:, 0].to(torch.int64) * sx + down_coors[:, 1].to(torch.int64)) * sy
            + down_coors[:, 2].to(torch.int64)
        ) * sz + down_coors[:, 3].to(torch.int64)

        uniq_keys, inv_map = torch.unique(keys, sorted=True, return_inverse=True)
        n_next = int(uniq_keys.numel())

        iz = uniq_keys % sz
        rem = uniq_keys // sz
        iy = rem % sy
        rem = rem // sy
        ix = rem % sx
        ib = rem // sx
        next_coors = torch.stack([ib, ix, iy, iz], dim=1).to(torch.int32)

        proj_feats = self.proj(feats)
        pooled = torch.empty((n_next, proj_feats.shape[1]), dtype=proj_feats.dtype, device=feats.device)
        idx = inv_map.unsqueeze(1).expand(-1, proj_feats.shape[1])
        pooled.scatter_reduce_(0, idx, proj_feats, reduce="amax", include_self=False)
        pooled = self.act(self.norm(pooled))
        return pooled, next_coors, inv_map, next_shape


class GridUnpooling(nn.Module):
    """Exact PTv3 stride-2 voxel grid upsampling with skip fusion (preserves exact voxel order)."""

    def __init__(
        self, in_channels: int, skip_channels: int, out_channels: int, use_bn: bool = True
    ) -> None:
        super().__init__()
        norm_cls = SafeBatchNorm1d if use_bn else nn.LayerNorm
        self.proj_up = nn.Sequential(
            nn.Linear(in_channels, out_channels, bias=False),
            norm_cls(out_channels),
            nn.GELU(),
        )
        self.proj_skip = nn.Sequential(
            nn.Linear(skip_channels, out_channels, bias=False),
            norm_cls(out_channels),
            nn.GELU(),
        )

    def forward(self, coarse_feats: Tensor, skip_feats: Tensor, inv_map: Tensor) -> Tensor:
        if skip_feats.shape[0] == 0:
            return skip_feats.new_empty((0, self.proj_up[0].out_features))
        up = self.proj_up(coarse_feats)[inv_map]
        return up + self.proj_skip(skip_feats)


class PointTransformerV3(nn.Module):
    """5-stage Encoder-Decoder Point Transformer v3 backbone drop-in compatible with MinkUNet."""

    def __init__(
        self,
        cs: Sequence[int] = (16, 32, 64, 128, 256, 256, 128, 96, 64, 64),
        enc_depths: Sequence[int] = (2, 2, 2, 4, 2),
        dec_depths: Sequence[int] = (2, 2, 2, 2),
        patch_size: int = 1024,
        mlp_ratio: float = 4.0,
        drop_path_rate: float = 0.1,
        use_spconv: bool = True,
    ) -> None:
        super().__init__()
        if len(cs) < 10:
            raise ValueError(f"PointTransformerV3 requires 10 plane entries, got {len(cs)}")
        self.patch_size = int(patch_size)
        self.use_spconv = bool(use_spconv and HAS_SPCONV and spconv is not None)
        use_bn = self.use_spconv

        in_ch = int(cs[0])
        enc_chs = [int(c) for c in cs[1:6]]  # strides 1, 2, 4, 8, 16
        dec_chs = [int(c) for c in cs[6:10]]  # strides 8, 4, 2, 1

        self.stem = nn.Sequential(
            nn.Linear(in_ch, enc_chs[0], bias=False),
            SafeBatchNorm1d(enc_chs[0]) if use_bn else nn.LayerNorm(enc_chs[0]),
            nn.GELU(),
        )

        # Linearly increasing DropPath schedule across encoder blocks (Pointcept standard)
        total_enc = sum(enc_depths)
        enc_dpr = [drop_path_rate * i / max(total_enc - 1, 1) for i in range(total_enc)]

        self.enc_pools = nn.ModuleList(
            [GridPooling(enc_chs[i], enc_chs[i + 1], use_bn=use_bn) for i in range(4)]
        )
        enc_stages: list[nn.ModuleList] = []
        dp_cursor = 0
        for s in range(5):
            stage_blocks = nn.ModuleList(
                [
                    PTv3Block(
                        channels=enc_chs[s],
                        num_heads=_choose_num_heads(enc_chs[s]),
                        patch_size=patch_size,
                        mlp_ratio=mlp_ratio,
                        drop_path=enc_dpr[dp_cursor + j],
                        indice_key=f"ptv3_enc{s}",
                        use_spconv=self.use_spconv,
                    )
                    for j in range(enc_depths[s])
                ]
            )
            dp_cursor += enc_depths[s]
            enc_stages.append(stage_blocks)
        self.enc_stages = nn.ModuleList(enc_stages)

        # Decoder stages 0..3 (strides 8, 4, 2, 1) with mirrored DropPath
        up_in_chs = [enc_chs[4], dec_chs[0], dec_chs[1], dec_chs[2]]
        skip_chs = [enc_chs[3], enc_chs[2], enc_chs[1], enc_chs[0]]
        self.dec_unpools = nn.ModuleList(
            [GridUnpooling(up_in_chs[i], skip_chs[i], dec_chs[i], use_bn=use_bn) for i in range(4)]
        )
        total_dec = sum(dec_depths)
        dec_dpr = [drop_path_rate * (total_dec - 1 - i) / max(total_dec - 1, 1) for i in range(total_dec)]
        dec_stages: list[nn.ModuleList] = []
        dp_cursor = 0
        for i in range(4):
            stage_blocks = nn.ModuleList(
                [
                    PTv3Block(
                        channels=dec_chs[i],
                        num_heads=_choose_num_heads(dec_chs[i]),
                        patch_size=patch_size,
                        mlp_ratio=mlp_ratio,
                        drop_path=dec_dpr[dp_cursor + j],
                        indice_key=f"ptv3_enc{3 - i}",
                        use_spconv=self.use_spconv,
                    )
                    for j in range(dec_depths[i])
                ]
            )
            dp_cursor += dec_depths[i]
            dec_stages.append(stage_blocks)
        self.dec_stages = nn.ModuleList(dec_stages)

        # Match MinkUNet.multiscale_channels: y1 (1/8), y2 (1/4), y3 (1/2)
        self.multiscale_channels: tuple[int, ...] = (dec_chs[0], dec_chs[1], dec_chs[2])
        self.out_channels = dec_chs[3]

    def _make_sp_template(
        self, feats: Tensor, coors_bxyz: Tensor, spatial_shape: Sequence[int], batch_size: int
    ):
        if not self.use_spconv:
            return None
        return spconv.SparseConvTensor(
            feats.contiguous(), coors_bxyz.contiguous(), list(spatial_shape), batch_size
        )

    def _run_stage(
        self,
        blocks: nn.ModuleList,
        feats: Tensor,
        coors_bxyz: Tensor,
        spatial_shape: Sequence[int],
        batch_size: int,
        orders: list[dict[str, Tensor | int]],
        sp_tmpl=None,
        order_offset: int = 0,
    ) -> tuple[Tensor, object]:
        if sp_tmpl is None:
            sp_tmpl = self._make_sp_template(feats, coors_bxyz, spatial_shape, batch_size)
        for b_idx, blk in enumerate(blocks):
            feats, sp_tmpl = blk(feats, sp_tmpl, orders[(b_idx + order_offset) % len(orders)])
        return feats, sp_tmpl

    def forward(
        self,
        voxel_feats: Tensor,
        coors_bxyz: Tensor,
        spatial_shape: Sequence[int],
        batch_size: int,
        return_multiscale: bool = False,
    ) -> Tensor | tuple[Tensor, list[tuple[Tensor, Tensor, int]]]:
        if voxel_feats.shape[0] == 0:
            empty_out = voxel_feats.new_empty((0, self.out_channels))
            if return_multiscale:
                pyramid = [
                    (voxel_feats.new_empty((0, ch)), coors_bxyz.new_empty((0, 4)), stride)
                    for ch, stride in zip(self.multiscale_channels, (8, 4, 2), strict=True)
                ]
                return empty_out, pyramid
            return empty_out

        # Encoder: strides 1 -> 2 -> 4 -> 8 -> 16
        feats = self.stem(voxel_feats)
        coors = coors_bxyz
        shape = [int(s) for s in spatial_shape]

        skips: list[tuple[Tensor, Tensor, list[int], list[dict[str, Tensor | int]], object]] = []
        inv_maps: list[Tensor] = []

        for s in range(5):
            orders = _precompute_stage_serialization(coors, batch_size, self.patch_size, num_orders=4)
            # Offset order by stage so every stage mixes both Z-order (0,1) and Hilbert (2,3)!
            feats, sp_tmpl = self._run_stage(
                self.enc_stages[s], feats, coors, shape, batch_size, orders, order_offset=2 * (s % 2)
            )
            if s < 4:
                skips.append((feats, coors, shape, orders, sp_tmpl))
                feats, coors, inv_map, shape = self.enc_pools[s](feats, coors, shape)
                inv_maps.append(inv_map)

        # Decoder: strides 8 (y1) -> 4 (y2) -> 2 (y3) -> 1 (y4)
        dec_outputs: list[tuple[Tensor, Tensor, int]] = []
        dec_strides = (8, 4, 2, 1)
        for d in range(4):
            skip_feats, skip_coors, skip_shape, skip_orders, skip_sp_tmpl = skips[3 - d]
            inv_map = inv_maps[3 - d]
            feats = self.dec_unpools[d](feats, skip_feats, inv_map)
            # Decoder uses the complementary curve family (Hilbert where encoder used Z-order and vice versa)
            feats, _ = self._run_stage(
                self.dec_stages[d],
                feats,
                skip_coors,
                skip_shape,
                batch_size,
                skip_orders,
                sp_tmpl=skip_sp_tmpl,
                order_offset=2 * (((3 - d) + 1) % 2),
            )
            dec_outputs.append((feats, skip_coors, dec_strides[d]))

        y4_feats = dec_outputs[3][0]
        if return_multiscale:
            return y4_feats, dec_outputs[:3]
        return y4_feats
