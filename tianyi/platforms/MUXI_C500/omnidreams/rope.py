"""Apply FlashDreams rotary embeddings to C500 attention heads."""

import torch


def apply_rotary_pos_emb(x, freqs, interleaved=False, inplace=True):
    half = x.size(-1) // 2
    angles = freqs[:, 0, 0, ::2] if interleaved else freqs[:, 0, 0, :half]
    angles = angles.float().view(1, x.size(1), 1, half)
    cos = angles.cos().to(x.dtype)
    sin = angles.sin().to(x.dtype)

    if interleaved:
        a, b = x.unflatten(-1, (half, 2)).unbind(-1)
        rotated = torch.stack((a * cos - b * sin, b * cos + a * sin), dim=-1).flatten(
            -2
        )
    else:
        a, b = x.chunk(2, dim=-1)
        rotated = torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)
    return x.copy_(rotated) if inplace else rotated
