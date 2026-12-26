"""BF16 attention for the single-card LingBot causal model."""

import torch
import torch.nn.functional as F


def sdpa(q, k, v):
    query, key, value = (x.transpose(1, 2).bfloat16() for x in (q, k, v))
    output = F.scaled_dot_product_attention(query, key, value)
    return output.transpose(1, 2).contiguous().to(q.dtype)


def grouped_attention(q, k, v):
    # Mirror the five A100 head groups. Each query slice sees the full history.
    groups = []
    for query, key, value in zip(q.chunk(5, 2), k.chunk(5, 2), v.chunk(5, 2)):
        parts = [sdpa(chunk, key, value) for chunk in query.split(512, 1)]
        groups.append(torch.cat(parts, dim=1))
    return torch.cat(groups, dim=2)
