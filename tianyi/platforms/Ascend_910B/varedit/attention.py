"""Attention for VAREdit's dense image tokens and packed text sequences."""

import torch
import torch.nn.functional as F
import torch_npu


def full_precision(query, key, value, scale):
    # Split queries only. Every softmax needs the entire key sequence.
    with torch.autocast(device_type=query.device.type, enabled=False):
        keys = key.transpose(-2, -1).float()
        values = value.float()
        outputs = []
        for chunk in query.split(256, dim=-2):
            scores = (chunk.float() @ keys) * scale
            outputs.append((scores.softmax(-1) @ values).to(query.dtype))
        return torch.cat(outputs, dim=-2)


def slow_attn(query, key, value, dropout_p=0, scale=None, attn_mask=None):
    if scale is None:
        scale = query.size(-1) ** -0.5
    if (
        query.device.type == "npu"
        and query.size(-1) <= 256
        and query.dtype == key.dtype == value.dtype
        and not dropout_p
        and attn_mask is None
    ):
        if query.dtype == torch.bfloat16:
            return full_precision(query, key, value, scale)
        if query.dtype == torch.float16:
            return torch_npu.npu_fusion_attention(
                query.contiguous(),
                key.contiguous(),
                value.contiguous(),
                query.size(1),
                "BNSD",
                scale=scale,
                keep_prob=1.0,
            )[0]
    return F.scaled_dot_product_attention(
        query.float(),
        key.float(),
        value.float(),
        scale=scale,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
    ).to(value.dtype)


def flash_attn_func(q, k, v, dropout_p=0, softmax_scale=None):
    result = slow_attn(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        dropout_p,
        softmax_scale,
    )
    return result.transpose(1, 2).contiguous()


def flash_attn_varlen_kvpacked_func(
    q,
    kv,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    dropout_p,
    softmax_scale,
):
    queries = cu_seqlens_q.tolist()
    keys = cu_seqlens_k.tolist()
    outputs = []
    for start, end, left, right in zip(queries, queries[1:], keys, keys[1:]):
        k, v = kv[left:right].unbind(1)
        result = flash_attn_func(
            q[None, start:end], k[None], v[None], dropout_p, softmax_scale
        )
        outputs.append(result[0])
    return torch.cat(outputs)
