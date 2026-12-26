"""Grouped-query attention for Cosmos3 Super on MLU590."""

import torch


def attention(query, key, value, *, is_causal, **kwargs):
    batch, length, heads, dim = query.shape
    _, keys, groups, _ = key.shape
    # Eight query heads share each key and value head.
    rows = heads // groups * length
    q = query.transpose(1, 2).reshape(batch * groups, rows, dim)
    k = key.transpose(1, 2).reshape(batch * groups, keys, dim)

    # Scale the product once, before rounding the scores to BF16.
    scores = torch.baddbmm(
        q.new_zeros((1, 1, 1)), q, k.transpose(1, 2), beta=0, alpha=dim**-0.5
    ).view(batch, heads, length, keys)
    if is_causal:
        mask = torch.ones(length, keys, device=query.device, dtype=torch.bool)
        scores.masked_fill_(mask.triu_(1), float("-inf"))
    weights = scores.softmax(dim=-1).view(batch, groups, rows, keys)
    output = weights @ value.transpose(1, 2)
    return output.view(batch, heads, length, dim).transpose(1, 2)
