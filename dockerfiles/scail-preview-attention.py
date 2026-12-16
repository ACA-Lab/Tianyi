"""SCAIL attention for a single video on MetaX C500."""

import torch
from torch.nn.functional import scaled_dot_product_attention


def flash_attention(
    q,
    k,
    v,
    k_lens=None,
    dropout_p=0.0,
    causal=False,
    window_size=(-1, -1),
    version=None,
):
    if tuple(window_size) != (-1, -1):
        raise ValueError("SCAIL-Preview requires full attention")
    if k_lens is not None:
        length = int(k_lens[0])
        k, v = k[:, :length], v[:, :length]

    # Match the Wan kernel's half-precision input casts before applying SDPA.
    output_dtype = q.dtype
    half = (torch.float16, torch.bfloat16)
    q, k, v = (x if x.dtype in half else x.bfloat16() for x in (q, k, v))
    result = scaled_dot_product_attention(
        q.to(v.dtype).transpose(1, 2),
        k.to(v.dtype).transpose(1, 2),
        v.transpose(1, 2),
        dropout_p=dropout_p,
        is_causal=causal,
    )
    return result.transpose(1, 2).contiguous().to(output_dtype)
