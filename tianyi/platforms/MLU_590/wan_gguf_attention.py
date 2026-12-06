"""Use native fused MLU attention with contiguous Wan queries and keys."""

import torch
from torch.nn.attention import SDPBackend


def native_qk_attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    *,
    scale=None,
    enable_gqa=False,
):
    query, key = query.contiguous(), key.contiguous()
    backend = torch.backends.mlu
    math_enabled = backend.math_sdp_enabled()
    backend.enable_math_sdp(False)
    try:
        selected = torch.ops.aten._fused_sdp_choice.default(
            query,
            key,
            value,
            attn_mask,
            dropout_p,
            is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )
        if selected != SDPBackend.OVERRIDEABLE:
            raise RuntimeError(
                "Wan self-attention requires the native fused MLU kernel"
            )
        return torch.nn.functional.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask,
            dropout_p,
            is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )
    finally:
        backend.enable_math_sdp(math_enabled)
