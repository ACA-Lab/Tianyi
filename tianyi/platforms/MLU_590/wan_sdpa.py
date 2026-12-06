"""Limit the attention score workspace for Wan on MLU590."""

import torch
from torch.nn.functional import scaled_dot_product_attention


def query_chunked_sdpa(
    q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs
):
    options = {"dropout_p": dropout_p, "is_causal": is_causal, **kwargs}
    if (
        q.device.type != "mlu"
        or q.device != k.device
        or q.device != v.device
        or q.dtype != k.dtype
        or q.dtype != v.dtype
        or q.ndim != 4
        or k.ndim != 4
        or v.ndim != 4
        or q.shape[:2] != k.shape[:2]
        or k.shape != v.shape
        or q.shape[-1] != v.shape[-1]
        or dropout_p
        or is_causal
    ):
        return scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, **options)

    batch, heads, tokens, _ = q.shape
    bytes_per_query = 2 * batch * heads * k.shape[-2] * q.element_size()
    if (
        tokens <= 64
        or tokens * bytes_per_query <= 1 << 30
        or (
            attn_mask is not None
            and attn_mask.ndim >= 2
            and attn_mask.shape[-2] not in (1, tokens)
        )
    ):
        return scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, **options)

    chunk = max(64, min(tokens, (6 << 30) // bytes_per_query)) // 64 * 64
    if chunk >= tokens:
        return scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, **options)

    output = torch.empty_like(q, memory_format=torch.contiguous_format)
    for start in range(0, tokens, chunk):
        stop = min(start + chunk, tokens)
        mask = attn_mask
        if mask is not None and mask.ndim >= 2 and mask.shape[-2] != 1:
            mask = mask[..., start:stop, :]
        output[..., start:stop, :] = scaled_dot_product_attention(
            q[..., start:stop, :].contiguous(), k, v, attn_mask=mask, **options
        )
    return output
