"""Attention and rotary embeddings for the CausVid KV cache."""

import torch
from torch.nn.functional import scaled_dot_product_attention


def attention(q, k, v, k_lens=None):
    if k_lens is not None and not (k_lens == k.size(1)).all():
        raise ValueError("CausVid requires full-length keys")
    output = scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    )
    return output.transpose(1, 2).contiguous()


def rotate(tokens, freqs, start, frames, height, width):
    time, rows, columns = freqs
    axes = (
        time[start : start + frames, None, None],
        rows[None, :height, None],
        columns[None, None, :width],
    )
    phases = torch.cat(
        [axis.expand(frames, height, width, -1, 2) for axis in axes], dim=-2
    )
    cosine, sine = phases.view(len(tokens), 1, -1, 2).unbind(-1)
    real, imag = tokens.float().unflatten(-1, (-1, 2)).unbind(-1)
    pairs = torch.stack(
        (real * cosine - imag * sine, imag * cosine + real * sine), dim=-1
    )
    return pairs.flatten(2)
