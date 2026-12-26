"""Limit the attention score workspace for Wan on MLU590."""

import os

import torch
from torch.nn.functional import scaled_dot_product_attention

ADAPTIVE_WORKSPACE = (
    os.environ.get("TIANYI_MLU_WAN_CAMERA_LOW_VRAM") == "1"
    or os.environ.get("TIANYI_MLU_WAN_SDPA_ADAPTIVE") == "1"
)


def query_chunked_sdpa(
    q,
    k,
    v,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    *,
    attention=scaled_dot_product_attention,
    score_multiplier=2,
    **kwargs,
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
        return attention(q, k, v, attn_mask=attn_mask, **options)

    batch, heads, tokens, _ = q.shape
    bytes_per_query = score_multiplier * batch * heads * k.shape[-2] * q.element_size()
    if (
        tokens <= 64
        or tokens * bytes_per_query <= 1 << 30
        or (
            attn_mask is not None
            and attn_mask.ndim >= 2
            and attn_mask.shape[-2] not in (1, tokens)
        )
    ):
        return attention(q, k, v, attn_mask=attn_mask, **options)

    budget = 6 << 30
    if ADAPTIVE_WORKSPACE:
        free, _ = torch.mlu.mem_get_info(q.device)
        budget = max(1 << 29, min(4 << 30, free // 5))
    chunk = max(64, min(tokens, budget // bytes_per_query)) // 64 * 64
    if chunk >= tokens:
        return attention(q, k, v, attn_mask=attn_mask, **options)

    output = torch.empty_like(q, memory_format=torch.contiguous_format)
    while True:
        try:
            for start in range(0, tokens, chunk):
                stop = min(start + chunk, tokens)
                mask = attn_mask
                if mask is not None and mask.ndim >= 2 and mask.shape[-2] != 1:
                    mask = mask[..., start:stop, :]
                query = q[..., start:stop, :]
                if not ADAPTIVE_WORKSPACE:
                    query = query.contiguous()
                output[..., start:stop, :] = attention(
                    query, k, v, attn_mask=mask, **options
                )
            return output
        except torch.OutOfMemoryError:
            if not ADAPTIVE_WORKSPACE or chunk <= 64:
                raise
        torch.mlu.empty_cache()
        chunk = max(64, chunk // 2)
