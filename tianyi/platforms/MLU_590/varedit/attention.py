"""Run VAREdit attention on MLU with PyTorch SDPA."""

import torch
from torch.nn.functional import scaled_dot_product_attention


def flash_attn_func(query, key, value, dropout_p=0.0, softmax_scale=None):
    result = scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        dropout_p=dropout_p,
        scale=softmax_scale,
    )
    return result.transpose(1, 2).contiguous()


def flash_attn_varlen_kvpacked_func(
    q,
    kv,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    dropout_p=0.0,
    softmax_scale=None,
):
    q_offsets = cu_seqlens_q.tolist()
    k_offsets = cu_seqlens_k.tolist()
    outputs = []
    for q_start, q_end, k_start, k_end in zip(
        q_offsets[:-1], q_offsets[1:], k_offsets[:-1], k_offsets[1:], strict=True
    ):
        query = q[q_start:q_end]
        key, value = kv[k_start:k_end].unbind(dim=1)
        if query.shape[0] > max_seqlen_q or key.shape[0] > max_seqlen_k:
            raise ValueError("VAREdit attention segment exceeds its declared length")
        segment = scaled_dot_product_attention(
            query.transpose(0, 1).unsqueeze(0),
            key.transpose(0, 1).unsqueeze(0),
            value.transpose(0, 1).unsqueeze(0),
            dropout_p=dropout_p,
            scale=softmax_scale,
        )
        outputs.append(segment.squeeze(0).transpose(0, 1))
    return torch.cat(outputs, dim=0) if outputs else torch.empty_like(q)
