"""Preserve ImgEdit Judge vision attention windows with C500 math SDPA."""

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    apply_rotary_pos_emb_vision,
)


def use_packed_attention(attention):
    def forward(
        hidden_states, cu_seqlens, rotary_pos_emb=None, position_embeddings=None
    ):
        length = hidden_states.shape[0]
        q, k, v = (
            attention.qkv(hidden_states)
            .reshape(length, 3, attention.num_heads, -1)
            .permute(1, 0, 2, 3)
            .unbind()
        )
        q, k = apply_rotary_pos_emb_vision(q, k, *position_embeddings)
        q, k, v = (tensor.transpose(0, 1).unsqueeze(0) for tensor in (q, k, v))
        mask = torch.zeros((1, length, length), dtype=torch.bool, device=q.device)
        offsets = cu_seqlens.tolist()
        for start, end in zip(offsets, offsets[1:]):
            mask[:, start:end, start:end] = True
        with sdpa_kernel(SDPBackend.MATH):
            output = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, scale=attention.scaling, enable_gqa=True
            )
        return attention.proj(output.transpose(1, 2).reshape(length, -1).contiguous())

    attention.forward = forward
