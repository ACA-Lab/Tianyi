"""Route masked SkyReels attention to the C500 and host implementations."""

from functools import wraps

import torch.nn.functional as F


def with_attention(forward, attention):
    @wraps(forward)
    def call(*args, **kwargs):
        original = F.scaled_dot_product_attention
        F.scaled_dot_product_attention = attention
        try:
            return forward(*args, **kwargs)
        finally:
            F.scaled_dot_product_attention = original

    return call


def install_attention(transformer):
    from para_attn import ops
    from para_attn.para_attn_interface import SparseKVAttnMode, UnifiedAttnMode

    sdpa = F.scaled_dot_product_attention
    ops.use_sageattn = False

    def text_attention(query, key, value, attn_mask=None, *args, **kwargs):
        if attn_mask is None:
            return sdpa(query, key, value, None, *args, **kwargs)
        result = sdpa(
            query.cpu(), key.cpu(), value.cpu(), attn_mask.cpu(), *args, **kwargs
        )
        return result.to(query.device)

    def video_attention(query, key, value, attn_mask=None, *args, **kwargs):
        if attn_mask is None:
            return sdpa(query, key, value, None, *args, **kwargs)
        # MACA wraps SDPA, so ParaAttention's function identity check misses it.
        # Drop masked text keys before attending over the video tokens.
        with SparseKVAttnMode.disable(), UnifiedAttnMode.disable():
            return ops._attention_forward_sparse_kv(
                query, key, value, attn_mask, *args, **kwargs
            )

    context = transformer.context_embedder
    context.forward = with_attention(context.forward, text_attention)
    transformer.call_transformer_blocks = with_attention(
        transformer.call_transformer_blocks, video_attention
    )
