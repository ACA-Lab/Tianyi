"""Limit the C500 attention workspace for full-resolution Kontext inputs."""

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa


def chunked_attention(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs
):
    if attn_mask is not None or dropout_p or is_causal or query.ndim != 4:
        return sdpa(query, key, value, attn_mask, dropout_p, is_causal, **kwargs)

    batch, heads, queries, _ = query.shape
    scores_per_row = batch * heads * key.size(-2)
    if queries * scores_per_row <= 1024**3:
        return sdpa(query, key, value, **kwargs)

    # Bound the score matrix while keeping all keys and values for each query.
    rows = max(1, min(4096, (512 * 1024**2) // scores_per_row))
    return torch.cat(
        [
            sdpa(block.contiguous(), key, value, **kwargs)
            for block in query.split(rows, dim=-2)
        ],
        dim=-2,
    )
