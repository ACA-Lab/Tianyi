"""Bound the RoPE workspace and preserve the Wan self-attention layout on MLU."""

import torch


def rotate(x, freqs):
    batch, tokens, heads, width = x.shape
    output = torch.empty_strided(
        x.shape,
        (tokens * heads * width, 1, tokens * width, tokens),
        device=x.device,
        dtype=x.dtype,
    )
    for start in range(0, tokens, 128):
        stop = min(start + 128, tokens)
        source = x[:, start:stop].to(freqs.dtype)
        source = source.reshape(batch, stop - start, heads, -1, 1, 2)
        frequency = freqs[:, start:stop]
        rotated = frequency[..., 0] * source[..., 0]
        rotated.addcmul_(frequency[..., 1], source[..., 1])
        output[:, start:stop].copy_(rotated.reshape_as(x[:, start:stop]).to(x.dtype))
    return output


def attention(q, k, v, *args, **kwargs):
    # Preserve the value layout used by the native MLU SDPA selector.
    q, k = q.contiguous(), k.contiguous()
    math_enabled = torch.backends.mlu.math_sdp_enabled()
    torch.backends.mlu.enable_math_sdp(False)
    try:
        return torch.nn.functional.scaled_dot_product_attention(
            q, k, v, *args, **kwargs
        )
    finally:
        torch.backends.mlu.enable_math_sdp(math_enabled)
