"""Bound the number of attention scores without splitting the token axis."""

import torch
from torch.nn.functional import scaled_dot_product_attention


def attention(query, key, value, mask=None):
    if mask is not None:
        raise ValueError("StableAnimator expects unmasked spatial and ID attention")
    # StableAnimator folds heads into the batch before the spatial and ID calls.
    batch = max(1, 2**26 // (query.shape[1] * key.shape[1]))
    chunks = zip(query.split(batch), key.split(batch), value.split(batch))
    return torch.cat(
        [
            scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])[:, 0]
            for q, k, v in chunks
        ]
    )
