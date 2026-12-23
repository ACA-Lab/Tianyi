"""Run packed and variable-length attention with PyTorch SDPA."""

import math

import torch
import torch.nn.functional as F

from tianyi.platforms.MLU_590.direct3d_s2.selection import gqa_lse_varlen


def flash_attn_func(q, k, v):
    heads = q.shape[2]
    if k.shape[2] != heads:
        repeat = heads // k.shape[2]
        k = k.repeat_interleave(repeat, dim=2)
        v = v.repeat_interleave(repeat, dim=2)
    output = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        scale=1 / math.sqrt(q.shape[-1]),
    )
    return output.transpose(1, 2)


def flash_attn_qkvpacked_func(qkv):
    return flash_attn_func(*qkv.unbind(dim=2))


def flash_attn_kvpacked_func(q, kv):
    return flash_attn_func(q, *kv.unbind(dim=2))


def flash_attn_varlen_func(
    q, k, v, cu_q, cu_k, max_q, max_k, *, causal=False, return_attn_probs=False
):
    if causal:
        raise ValueError("Direct3D-S2 requires bidirectional attention")
    if return_attn_probs:
        output, lse = gqa_lse_varlen(q, k, v, cu_q, cu_k)
        return output, lse, None
    offsets_q = cu_q.tolist()
    offsets_k = cu_k.tolist()
    outputs = []
    for start, end, left, right in zip(
        offsets_q[:-1], offsets_q[1:], offsets_k[:-1], offsets_k[1:], strict=True
    ):
        outputs.append(
            flash_attn_func(
                q[None, start:end], k[None, left:right], v[None, left:right]
            )[0]
        )
    return torch.cat(outputs)


def flash_attn_varlen_qkvpacked_func(qkv, offsets, length):
    return flash_attn_varlen_func(*qkv.unbind(dim=1), offsets, offsets, length, length)


def flash_attn_varlen_kvpacked_func(q, kv, cu_q, cu_k, max_q, max_k):
    return flash_attn_varlen_func(q, *kv.unbind(dim=1), cu_q, cu_k, max_q, max_k)
