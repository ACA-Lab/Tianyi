from itertools import count

import torch.nn.functional as F

from tianyi.platforms.Ascend_910B.noise import sfu_noise

# MuseV launches a fresh process per prompt. Each draw consumes one Philox block per thread.
_blocks = count()


def draw_noise(shape, generator, device, dtype):
    return sfu_noise(
        shape, generator=generator, device=device, dtype=dtype, counter=next(_blocks)
    )


def sdpa(query, key, value, attn_bias=None, op=None, scale=None):
    """MuseV folds the attention heads into the batch dimension."""
    if op is not None:
        raise ValueError("MuseV on Ascend uses PyTorch SDPA.")
    return F.scaled_dot_product_attention(
        query[:, None],
        key[:, None],
        value[:, None],
        attn_mask=attn_bias[:, None] if attn_bias is not None else None,
        scale=scale,
    )[:, 0]
