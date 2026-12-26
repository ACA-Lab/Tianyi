"""Run masked joint attention in query blocks with native MLU SDPA."""

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def fused_attention(query, key, value, mask):
    backend = torch.ops.aten._fused_sdp_choice(query, key, value, mask, 0.0, False)
    if backend != SDPBackend.OVERRIDEABLE:
        raise RuntimeError(
            f"Expected native MLU fused attention, got backend {backend}"
        )
    return F.scaled_dot_product_attention(query, key, value, attn_mask=mask)


def joint_attention(query, key, value, mask):
    batch, heads, tokens, channels = query.shape
    if mask.dtype != torch.bool or mask.shape != (batch, tokens):
        raise ValueError("Expected a boolean HunyuanVideo attention mask")
    output = query.new_empty((batch, tokens, heads, channels))
    key_mask = mask[:, None, None, :]
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.OVERRIDEABLE]):
        for start in range(0, tokens, 256):
            end = min(start + 256, tokens)
            tile = fused_attention(query[:, :, start:end], key, value, key_mask)
            tile = tile.masked_fill(~mask[:, None, start:end, None], 0)
            output[:, start:end].copy_(tile.transpose(1, 2))
    return output.transpose(1, 2)
