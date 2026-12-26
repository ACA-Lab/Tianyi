"""Preserve the legacy independent-head attention calculation on MACA."""

import torch
from torch.nn.functional import scaled_dot_product_attention


def attention(self, query, key, value, attention_mask):
    """Replace the unsupported xFormers kernel, retaining head layout and scale."""
    assert query.dtype == key.dtype == value.dtype == torch.float32
    assert (
        query.ndim == key.ndim == value.ndim == 3
        and query.shape[0] == key.shape[0] == value.shape[0]
    )
    if attention_mask is not None:
        if attention_mask.ndim == 2:
            attention_mask = attention_mask.unsqueeze(0)
        if attention_mask.dtype != query.dtype:
            raise ValueError("Expected the original floating additive attention bias")
        attention_mask = attention_mask.expand(
            query.shape[0], query.shape[1], key.shape[1]
        )
    batches = []
    for first in range(0, query.shape[0], 8):
        q = query[first : first + 8]
        k = key[first : first + 8]
        v = value[first : first + 8]
        pieces = []
        for left in range(0, q.shape[1], 1024):
            bias = (
                None
                if attention_mask is None
                else attention_mask[first : first + 8, left : left + 1024].unsqueeze(1)
            )
            block = scaled_dot_product_attention(
                q[:, left : left + 1024].unsqueeze(1),
                k.unsqueeze(1),
                v.unsqueeze(1),
                attn_mask=bias,
                dropout_p=0.0,
                is_causal=False,
                scale=self.scale,
            )
            pieces.append(block.squeeze(1))
        batches.append(torch.cat(pieces, dim=1))
    return self.reshape_batch_dim_to_heads(torch.cat(batches, dim=0))
