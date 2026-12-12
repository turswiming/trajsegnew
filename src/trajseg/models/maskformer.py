"""MaskFormer Transformer decoder head for 3D point cloud instance segmentation."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class TransformerDecoderLayer(nn.Module):
    """Pre-norm Cross-Attention + Self-Attention + FFN decoder layer."""

    def __init__(
        self,
        embed_dim: int = 256,
        n_head: int = 8,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.norm_slot1 = nn.LayerNorm(embed_dim)
        self.norm_slot2 = nn.LayerNorm(embed_dim)
        self.norm_pre_ff = nn.LayerNorm(embed_dim)

        self.cross_attn = nn.MultiheadAttention(embed_dim, n_head, batch_first=True)
        self.self_attn = nn.MultiheadAttention(embed_dim, n_head, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(
        self,
        slot: Tensor,
        point_feats: Tensor,
        pos_enc: Tensor | None = None,
        key_padding_mask: Tensor | None = None,
    ) -> Tensor:
        """
        Args:
            slot: `[B, K, D]` query embeddings.
            point_feats: `[B, N, D]` point embeddings.
            pos_enc: Optional `[B, N, D]` 3D positional encoding added to keys.
            key_padding_mask: Optional `[B, N]` bool mask (`True` = ignore padded token).
        """
        q = self.norm_slot1(slot)
        k = point_feats + pos_enc if pos_enc is not None else point_feats
        attn_out, _ = self.cross_attn(
            query=q,
            key=k,
            value=point_feats,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        slot = slot + attn_out

        q2 = self.norm_slot2(slot)
        self_out, _ = self.self_attn(query=q2, key=q2, value=q2, need_weights=False)
        slot = slot + self_out

        slot = slot + self.mlp(self.norm_pre_ff(slot))
        return slot


class MaskFormerHead(nn.Module):
    """Query-based Transformer head producing per-slot object embeddings `[B, K, D]`."""

    def __init__(
        self,
        n_slot: int,
        input_dim: int = 32,
        n_transformer_layer: int = 2,
        transformer_embed_dim: int = 256,
        transformer_n_head: int = 8,
        transformer_hidden_dim: int = 256,
        input_pos_enc: bool = False,
    ) -> None:
        super().__init__()
        self.n_slot = n_slot
        self.query = nn.Embedding(n_slot, transformer_embed_dim)

        self.mlp_input = nn.Sequential(
            nn.Linear(input_dim, transformer_embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(transformer_embed_dim, transformer_embed_dim),
        )
        self.norm_input = nn.LayerNorm(transformer_embed_dim)

        if input_pos_enc:
            self.input_pos_enc: nn.Module | None = nn.Sequential(
                nn.Linear(3, transformer_embed_dim),
                nn.ReLU(inplace=True),
                nn.Linear(transformer_embed_dim, transformer_embed_dim),
            )
        else:
            self.input_pos_enc = None

        self.transformer_layers = nn.ModuleList(
            [
                TransformerDecoderLayer(
                    embed_dim=transformer_embed_dim,
                    n_head=transformer_n_head,
                    hidden_dim=transformer_hidden_dim,
                )
                for _ in range(n_transformer_layer)
            ]
        )

    def forward(
        self,
        point_feats: Tensor,
        point_pos: Tensor,
        key_padding_mask: Tensor | None = None,
    ) -> Tensor:
        bsz = point_feats.shape[0]
        slot_ids = torch.arange(self.n_slot, device=point_feats.device).unsqueeze(0).expand(bsz, -1)
        slot = self.query(slot_ids)

        inputs = self.norm_input(self.mlp_input(point_feats))
        pos_enc = self.input_pos_enc(point_pos) if self.input_pos_enc is not None else None

        for layer in self.transformer_layers:
            slot = layer(slot, inputs, pos_enc=pos_enc, key_padding_mask=key_padding_mask)
        return slot
