"""Full attention over the keys selected by DreamX's rolling cache."""

import torch
from torch.nn.functional import scaled_dot_product_attention


def attention(q, k, v, k_lens=None, window_size=(-1, -1)):
    if q.shape[0] != 1 or window_size != (-1, -1):
        raise ValueError("DreamX expects one clip and a preselected key window")
    length = k.shape[1] if k_lens is None else int(k_lens[0])
    dtype = v.dtype if v.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    out = scaled_dot_product_attention(
        q.to(dtype).transpose(1, 2).contiguous(),
        k[:, :length].to(dtype).transpose(1, 2).contiguous(),
        v[:, :length].to(dtype).transpose(1, 2).contiguous(),
    )
    return out.transpose(1, 2).contiguous().to(q.dtype)
