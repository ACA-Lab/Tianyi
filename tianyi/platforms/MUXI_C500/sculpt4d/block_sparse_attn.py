"""Sculpt4D temporal attention for a shared 128-token block mask."""

from functools import lru_cache

import numpy as np
import torch
from torch.nn.functional import scaled_dot_product_attention

BLOCK_SIZE = 128


@lru_cache(maxsize=2)
def token_groups(mask_bytes, size, device):
    mask = np.frombuffer(mask_bytes, dtype=np.uint8).reshape(size, size)
    groups = {}
    for index, row in enumerate(mask):
        groups.setdefault(row.tobytes(), []).append(index)

    def tokens(blocks):
        indices = np.asarray(blocks)[:, None] * BLOCK_SIZE + np.arange(BLOCK_SIZE)
        return torch.as_tensor(indices.ravel(), device=device, dtype=torch.long)

    return [
        (tokens(rows), tokens(np.flatnonzero(mask[rows[0]])))
        for rows in groups.values()
    ]


def block_sparse_attn_func(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    head_mask_type,
    streaming_info,
    base_blockmask,
    max_seqlen_q,
    max_seqlen_k,
    p_dropout=0.0,
    softmax_scale=None,
    is_causal=False,
    exact_streaming=False,
    return_attn_probs=False,
):
    # All batch items and heads share the same temporal mask.
    mask = base_blockmask[0, 0].to(torch.uint8).cpu().numpy()
    batch = len(cu_seqlens_q) - 1
    shape = (batch, max_seqlen_q, *q.shape[1:])
    query, key, value = (tensor.reshape(shape) for tensor in (q, k, v))
    output = torch.empty_like(query, memory_format=torch.contiguous_format)
    for rows, columns in token_groups(mask.tobytes(), len(mask), q.device):
        attention = scaled_dot_product_attention(
            query.index_select(1, rows).transpose(1, 2),
            key.index_select(1, columns).transpose(1, 2),
            value.index_select(1, columns).transpose(1, 2),
            dropout_p=p_dropout,
            is_causal=is_causal,
            scale=softmax_scale,
        )
        output.index_copy_(1, rows, attention.transpose(1, 2))
    return output.reshape_as(q)
