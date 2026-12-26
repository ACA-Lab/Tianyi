"""Attention and rotary embeddings for the single-card ATI sampler."""

import ctypes
from functools import lru_cache

import torch
import torch.nn.functional as F


def flash_attention(q, k, v, *, k_lens=None, dropout_p=0.0, causal=False, version=None):
    # ATI samples one video at a time. Only cross-attention trims context padding.
    if k_lens is not None:
        length = int(k_lens[0])
        k, v = k[:, :length], v[:, :length]
    dtype = v.dtype if v.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    result = F.scaled_dot_product_attention(
        q.to(dtype).transpose(1, 2),
        k.to(dtype).transpose(1, 2),
        v.to(dtype).transpose(1, 2),
        dropout_p=dropout_p,
        is_causal=causal,
    )
    return result.transpose(1, 2).contiguous().to(q.dtype)


@lru_cache(maxsize=1)
def phases(freqs, grid, length):
    frames, height, width = grid
    third = freqs.shape[1] // 3
    time, y, x = freqs.split([freqs.shape[1] - 2 * third, third, third], dim=1)
    shape = (frames, height, width, -1)
    rows = torch.cat(
        [
            time[:frames, None, None].expand(shape),
            y[None, :height, None].expand(shape),
            x[None, None, :width].expand(shape),
        ],
        dim=-1,
    ).flatten(0, 2)
    return F.pad(rows, (0, 0, 0, length - len(rows)), value=1)


@lru_cache(maxsize=1)
def rotation_kernel():
    rotate = ctypes.CDLL("/opt/tianyi/ati_rope.so").rotate
    rotate.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 4
    rotate.restype = None
    return rotate


def rope_apply(x, grid_sizes, freqs):
    # MLU590 lacks FP64. Multiply complex pairs on the host in bounded tiles,
    # then round to FP32 before attention, as in the four-rank sampler.
    batch, length, heads, dim = x.shape
    if batch != 1 or dim % 4 or x.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"Unsupported ATI rotary input {x.shape}, {x.dtype}")
    if (
        freqs.device.type != "cpu"
        or freqs.dtype != torch.complex128
        or freqs.shape[1] * 2 != dim
    ):
        raise ValueError("ATI requires a complex128 CPU frequency table")
    phase = phases(freqs, tuple(grid_sizes[0].tolist()), length)
    rotate = rotation_kernel()
    output = torch.empty_like(x, dtype=torch.float32)
    tile = 2048
    scratch = torch.empty((min(tile, length), heads, dim), dtype=torch.float64)
    for start in range(0, length, tile):
        block = x[0, start : start + tile].contiguous().cpu()
        rotate(
            block.data_ptr(),
            phase[start].data_ptr(),
            scratch.data_ptr(),
            len(block),
            heads,
            dim,
            x.dtype == torch.bfloat16,
        )
        output[0, start : start + tile].copy_(scratch[: len(block)].float())
    return output
