"""Apply SDPA to each packed attention segment in the Bernini T2V renderer."""

import torch
from torch.nn.functional import scaled_dot_product_attention


def flash_attn_func(
    query,
    key,
    value,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    deterministic=False,
):
    if dropout_p or causal or window_size != (-1, -1) or softcap:
        raise NotImplementedError("Bernini T2V requires unmasked inference attention")
    result = scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        scale=softmax_scale,
    )
    return result.transpose(1, 2).contiguous()


def flash_attn_varlen_func(
    query,
    key,
    value,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    **options,
):
    query_offsets = cu_seqlens_q.cpu().tolist()
    key_offsets = cu_seqlens_k.cpu().tolist()
    return torch.cat(
        [
            flash_attn_func(
                query[q0:q1].unsqueeze(0),
                key[k0:k1].unsqueeze(0),
                value[k0:k1].unsqueeze(0),
                **options,
            ).squeeze(0)
            for q0, q1, k0, k1 in zip(
                query_offsets[:-1],
                query_offsets[1:],
                key_offsets[:-1],
                key_offsets[1:],
                strict=True,
            )
        ]
    )


def unpad_input(*args, **kwargs):
    raise NotImplementedError("Bernini T2V does not use padded vision inputs")
