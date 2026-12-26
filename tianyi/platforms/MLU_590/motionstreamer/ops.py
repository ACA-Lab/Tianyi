"""Real-valued rotary positions and lossless attention scales for MLU590."""

import struct

import torch


def build_rope_cache(seq_len, n_elem, dtype, device, base=10000):
    theta = 1.0 / (
        base ** (torch.arange(0, n_elem, 2, dtype=dtype, device=device) / n_elem)
    )
    sequence = torch.arange(seq_len, dtype=dtype, device=device)
    phase = torch.outer(sequence, theta).float()
    return torch.stack((phase.cos(), phase.sin()), dim=-1)


def apply_rope(value, rope_cache):
    x = value.transpose(1, 2)
    pairs = x.float().reshape(*x.shape[:-1], -1, 2)
    cache = rope_cache[: x.shape[1]].reshape(1, x.shape[1], 1, pairs.shape[-2], 2)
    real, imag = pairs.unbind(-1)
    cos, sin = cache.unbind(-1)
    rotated = torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1)
    return rotated.flatten(3).transpose(1, 2).type_as(value)


def load_scale_bits(_module, state, prefix, *_args):
    key = prefix + "scale"
    if state[key].dtype == torch.float64:
        state[key] = state[key].contiguous().view(torch.int64)


def scale_value(bits):
    # SDPA takes a host scalar. Keep the checkpoint's FP64 bits in an MLU int64.
    return struct.unpack("d", struct.pack("q", bits.item()))[0]
