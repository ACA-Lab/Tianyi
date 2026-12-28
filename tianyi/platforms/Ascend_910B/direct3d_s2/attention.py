"""Dense attention and padded windows for Direct3D-S2."""

import math

import numpy as np
import torch
import torch.nn.functional as F

from tianyi.platforms.Ascend_910B.direct3d_s2.selection import compressed_attention


def flash_attn_func(q, k, v):
    if q.shape[2] != k.shape[2]:
        repeat = q.shape[2] // k.shape[2]
        k = k.repeat_interleave(repeat, dim=2)
        v = v.repeat_interleave(repeat, dim=2)
    result = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        scale=1 / math.sqrt(q.shape[-1]),
    )
    return result.transpose(1, 2)


def flash_attn_qkvpacked_func(qkv):
    return flash_attn_func(*qkv.unbind(2))


def flash_attn_kvpacked_func(q, kv):
    return flash_attn_func(q, *kv.unbind(2))


def _windows(q, k, v, offsets):
    # Pad each window to the next power of two and cap the batch at 16M scores.
    starts = offsets.cpu().numpy()
    lengths = np.diff(starts)
    sizes = 2 ** np.ceil(np.log2(lengths)).astype(int)
    result = torch.empty_like(q)
    for size in np.unique(sizes):
        batch = max(1, (1 << 24) // (size * size * q.shape[1]))
        windows = np.flatnonzero(sizes == size)
        for first in range(0, len(windows), batch):
            group = windows[first : first + batch]
            positions = np.arange(size)[None, :]
            valid = positions < lengths[group, None]
            indices = starts[group, None] + positions
            take = torch.from_numpy(np.where(valid, indices, 0).ravel()).to(q.device)
            mask = torch.from_numpy(valid).to(q.device)[:, None, None, :]
            inputs = [
                x.index_select(0, take)
                .view(len(group), int(size), *x.shape[1:])
                .transpose(1, 2)
                for x in (q, k, v)
            ]
            values = F.scaled_dot_product_attention(
                *inputs, attn_mask=mask, scale=1 / math.sqrt(q.shape[-1])
            )
            source = torch.from_numpy(np.flatnonzero(valid)).to(q.device)
            target = torch.from_numpy(indices[valid]).to(q.device)
            flat = values.transpose(1, 2).reshape(-1, *q.shape[1:])
            result.index_copy_(0, target, flat.index_select(0, source))
    return result


def flash_attn_varlen_func(
    q, k, v, cu_q, cu_k, max_q, max_k, *, causal=False, return_attn_probs=False
):
    if causal:
        raise ValueError("Direct3D-S2 uses bidirectional attention")
    if return_attn_probs:
        output, lse = compressed_attention(q, k, v, cu_q, cu_k)
        return output, lse, None
    if q.shape[1] != k.shape[1]:
        repeat = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
    if len(cu_q) > 2 and torch.equal(cu_q, cu_k):
        return _windows(q, k, v, cu_q)
    queries, keys = cu_q.tolist(), cu_k.tolist()
    return torch.cat(
        [
            flash_attn_func(q[None, a:b], k[None, c:d], v[None, c:d])[0]
            for a, b, c, d in zip(
                queries[:-1], queries[1:], keys[:-1], keys[1:], strict=True
            )
        ]
    )


def flash_attn_varlen_qkvpacked_func(qkv, offsets, length):
    return flash_attn_varlen_func(*qkv.unbind(1), offsets, offsets, length, length)


def flash_attn_varlen_kvpacked_func(q, kv, cu_q, cu_k, max_q, max_k):
    return flash_attn_varlen_func(q, *kv.unbind(1), cu_q, cu_k, max_q, max_k)
