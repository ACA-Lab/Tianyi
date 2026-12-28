"""Run SparseViewDiT cross-attention one diagonal block at a time."""

import math

import torch
import torch_npu


def block_attention(query, key, value, query_lengths, key_lengths):
    outputs = []
    for block in zip(
        query.split(query_lengths, 1),
        key.split(key_lengths, 1),
        value.split(key_lengths, 1),
        strict=True,
    ):
        q, k, v = (x.transpose(1, 2).contiguous() for x in block)
        attention = torch_npu.npu_fusion_attention(
            q,
            k,
            v,
            q.size(1),
            "BNSD",
            scale=1 / math.sqrt(q.size(-1)),
            keep_prob=1.0,
            sparse_mode=0,
        )[0]
        outputs.append(attention.transpose(1, 2))
    return torch.cat(outputs, dim=1)
