"""Route SLA query blocks to their top scoring keys."""

import math

import torch
import torch.nn.functional as F


def mean_pool(value, block):
    length = value.size(-2)
    count = math.ceil(length / block)
    padded = F.pad(value, (0, 0, 0, count * block - length))
    sizes = (length - torch.arange(count, device=value.device) * block).clamp(max=block)
    pooled = padded.unflatten(-2, (count, block)).sum(dim=-2, dtype=torch.float32)
    return (pooled / sizes[:, None]).to(value.dtype)


def get_block_map(q, k, topk_ratio, BLKQ, BLKK):
    centered = k - k.mean(dim=-2, keepdim=True)
    score = mean_pool(q, BLKQ) @ mean_pool(centered, BLKK).transpose(-1, -2)
    topk = min(score.size(-1), int(topk_ratio * score.size(-1)))
    lookup = torch.topk(score, topk, dim=-1, sorted=False).indices
    sparse_map = torch.zeros_like(score, dtype=torch.int8).scatter_(-1, lookup, 1)
    return sparse_map, lookup, topk
