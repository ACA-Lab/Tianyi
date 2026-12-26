"""Bound C500 vision SDPA memory without changing the attention mask."""

import torch
import torch.nn.functional as F
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLVisionSdpaAttention,
    apply_rotary_pos_emb_vision,
)


def configure():
    original = Qwen2_5_VLVisionSdpaAttention.forward

    def forward(
        self, hidden_states, cu_seqlens, rotary_pos_emb=None, position_embeddings=None
    ):
        length = hidden_states.shape[0]
        if length <= 4096:
            return original(
                self, hidden_states, cu_seqlens, rotary_pos_emb, position_embeddings
            )
        q, k, v = (
            self.qkv(hidden_states)
            .reshape(length, 3, self.num_heads, -1)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        if position_embeddings is None:
            embedding = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
            position_embeddings = embedding.cos(), embedding.sin()
        q, k = apply_rotary_pos_emb_vision(q, k, *position_embeddings)
        q = q.transpose(0, 1).unsqueeze(0)
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)
        indices = torch.arange(length, device=q.device)
        blocks = torch.bucketize(indices, cu_seqlens[1:].contiguous(), right=True)
        chunks = []
        for start in range(0, length, 512):
            end = start + 512
            mask = blocks[start:end, None] == blocks[None, :]
            chunks.append(
                F.scaled_dot_product_attention(q[:, :, start:end], k, v, attn_mask=mask)
            )
        attended = (
            torch.cat(chunks, dim=2).squeeze(0).transpose(0, 1).reshape(length, -1)
        )
        return self.proj(attended)

    Qwen2_5_VLVisionSdpaAttention.forward = forward
