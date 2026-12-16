"""Attention kernels for the NVComposer FP16 model on MACA."""

import torch


@torch.autocast("cuda", enabled=False)
def scores(equation, query, key):
    return torch.einsum(equation, query.float(), key.float())


@torch.autocast("cuda", enabled=False)
def weighted_values(logits, value):
    return torch.einsum("bij,bjd->bid", logits.softmax(dim=-1), value.float())


def multiview_attention(query, key, value, bias):
    scale = query.shape[-1] ** -0.5
    transposed = key.transpose(-2, -1)
    outputs = []
    for start in range(0, query.shape[1], 1024):
        rows = slice(start, start + 1024)
        logits = torch.matmul(query[:, rows], transposed) * scale
        if bias is not None:
            logits = logits + bias[:, rows]
        outputs.append(torch.matmul(logits.softmax(dim=-1), value))
    return torch.cat(outputs, dim=1)
