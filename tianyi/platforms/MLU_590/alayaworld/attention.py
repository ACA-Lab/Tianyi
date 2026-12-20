"""Use PyTorch SDPA for AlayaWorld's dense and packed attention."""

import torch
from torch.nn.functional import scaled_dot_product_attention


def flash_attn_func(
    q,
    k,
    v,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
):
    if q.size(2) != k.size(2):
        repeats = q.size(2) // k.size(2)
        k = k.repeat_interleave(repeats, dim=2)
        v = v.repeat_interleave(repeats, dim=2)
    left, right = window_size
    mask = None
    if causal or left >= 0 or right >= 0:
        # FlashAttention aligns the ends of the query and key sequences.
        center = (
            torch.arange(q.size(1), device=q.device)[:, None] + k.size(1) - q.size(1)
        )
        key = torch.arange(k.size(1), device=q.device)[None, :]
        mask = torch.ones((q.size(1), k.size(1)), dtype=torch.bool, device=q.device)
        if causal:
            mask &= key <= center
        if left >= 0:
            mask &= key >= center - left
        if right >= 0:
            mask &= key <= center + right
    out = scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=mask,
        dropout_p=dropout_p,
        scale=softmax_scale,
    )
    return out.transpose(1, 2).contiguous()


def flash_attn_varlen_func(
    q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, **kwargs
):
    queries = cu_seqlens_q.cpu().tolist()
    keys = cu_seqlens_k.cpu().tolist()
    outputs = []
    for i in range(len(queries) - 1):
        start, stop = keys[i : i + 2]
        outputs.append(
            flash_attn_func(
                q[None, queries[i] : queries[i + 1]],
                k[None, start:stop],
                v[None, start:stop],
                **kwargs,
            ).squeeze(0)
        )
    return torch.cat(outputs)
