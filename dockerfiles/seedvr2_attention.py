"""Compute SeedVR's independent packed attention windows with PyTorch SDPA."""

import torch
from torch.nn.functional import scaled_dot_product_attention


def varlen_attention(
    q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, deterministic=False
):
    outputs = []
    for i in range(cu_seqlens_q.numel() - 1):
        qa, qb = cu_seqlens_q[i : i + 2].tolist()
        ka, kb = cu_seqlens_k[i : i + 2].tolist()
        query = q[qa:qb].transpose(0, 1)[None]
        key = k[ka:kb].transpose(0, 1)[None]
        value = v[ka:kb].transpose(0, 1)[None]
        outputs.append(
            scaled_dot_product_attention(query, key, value)[0].transpose(0, 1)
        )
    return torch.cat(outputs)
