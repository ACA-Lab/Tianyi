"""Approximate the first CUDA normal draw using signed MLU tensor arithmetic."""

import math

import torch

A100_THREADS = 108 * 2048
WORD_MASK = (1 << 32) - 1


def signed_word(value):
    return value if value < (1 << 31) else value - (1 << 32)


def high_half(word):
    return (word >> 16) & 65535


def multiply_words(word, constant):
    low, high = word & 65535, high_half(word)
    constant_low, constant_high = constant & 65535, constant >> 16
    product = low * constant_low
    middle = high * constant_low + high_half(product)
    upper = low * constant_high + (middle & 65535)
    return (
        high * constant_high + high_half(middle) + high_half(upper),
        ((upper & 65535) << 16) | (product & 65535),
    )


def unsigned_float(word):
    return high_half(word).float() * 65536.0 + (word & 65535).float()


def initial_noise(seed, shape, device, *, dtype):
    # These latent shapes use a full A100 launch and fit in one normal4 draw.
    size = math.prod(shape)
    if not A100_THREADS <= size <= 4 * A100_THREADS:
        raise ValueError(f"Unsupported initial noise shape {shape}")
    indices = torch.arange(size, dtype=torch.int32, device=device)
    lane = torch.div(indices, A100_THREADS, rounding_mode="floor")
    c2 = indices - lane * A100_THREADS
    c0 = c1 = c3 = torch.zeros_like(c2)
    k0 = torch.full_like(c2, signed_word(seed & WORD_MASK))
    k1 = torch.full_like(c2, signed_word((seed >> 32) & WORD_MASK))
    for _ in range(10):
        hi0, lo0 = multiply_words(c0, 0xD2511F53)
        hi1, lo1 = multiply_words(c2, 0xCD9E8D57)
        c0, c1, c2, c3 = hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0
        k0 = k0 + signed_word(0x9E3779B9)
        k1 = k1 + signed_word(0xBB67AE85)

    # Match the archived FP32 approximation of CUDA's normal4 transform.
    unit = 2**-32
    angle_unit = unit * 6.2831854820251465
    x = torch.where(lane < 2, c0, c2)
    y = torch.where(lane < 2, c1, c3)
    radius = torch.sqrt(torch.log(unsigned_float(x) * unit + unit / 2) * -2.0)
    angle = unsigned_float(y) * angle_unit + angle_unit / 2
    value = torch.where((lane & 1) == 0, torch.sin(angle), torch.cos(angle)) * radius
    return (value * 1.0 + 0.0).to(dtype=dtype).reshape(shape)
