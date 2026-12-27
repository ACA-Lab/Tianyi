"""Accumulate attention scores and values in FP32 on the NPU."""

from contextlib import contextmanager

import torch
import torch.nn.functional as F


def attention(query, key, value, mask, scale):
    factor = query.shape[-1] ** -0.5 if scale is None else scale
    scores = (query.float() @ key.float().transpose(-2, -1)) * factor
    if mask is not None:
        if mask.dtype == torch.bool:
            scores.masked_fill_(~mask, -torch.inf)
        else:
            scores.add_(mask.float())
    weights = scores.softmax(-1)
    if mask is not None:
        weights = torch.where(
            (scores == -torch.inf).all(-1, keepdim=True), 0.0, weights
        )
    return (weights @ value.float()).to(query.dtype)


@contextmanager
def fp32_attention(
    *,
    dtype=torch.float16,
    heads=None,
    head_dim=None,
    query_chunk=None,
    chunk_threshold=8192,
    select=None,
):
    native = F.scaled_dot_product_attention

    def dispatch(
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
        if (
            query.device.type == "npu"
            and query.dtype == dtype
            and (heads is None or query.shape[1] == heads)
            and (head_dim is None or query.shape[-1] == head_dim)
            and not (dropout_p or is_causal or enable_gqa)
            and (select is None or select(query, key, attn_mask))
        ):
            if query_chunk and query.size(-2) > chunk_threshold and attn_mask is None:
                return torch.cat(
                    [
                        attention(q, key, value, None, scale)
                        for q in query.split(query_chunk, dim=-2)
                    ],
                    dim=-2,
                )
            return attention(query, key, value, attn_mask, scale)
        return native(
            query,
            key,
            value,
            attn_mask,
            dropout_p,
            is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )

    F.scaled_dot_product_attention = dispatch
    try:
        yield
    finally:
        F.scaled_dot_product_attention = native
