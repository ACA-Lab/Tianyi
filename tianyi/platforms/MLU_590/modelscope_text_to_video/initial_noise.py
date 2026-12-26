"""Approximate the A100 Philox normal stream for the requested tensor shape."""

from math import prod

import torch

SHAPE = (1, 4, 200, 40, 72)
A100_THREADS = 108 * 2048
WORD_MASK = (1 << 32) - 1


def signed_word(value):
    return value if value < (1 << 31) else value - (1 << 32)


def high_half(word):
    return (word >> 16) & 65535


def multiply_words(word, constant):
    word_low, word_high = word & 65535, high_half(word)
    constant_low, constant_high = constant & 65535, constant >> 16
    low = word_low * constant_low
    middle = word_high * constant_low + high_half(low)
    high = word_low * constant_high + (middle & 65535)
    return (
        word_high * constant_high + high_half(middle) + high_half(high),
        ((high & 65535) << 16) | (low & 65535),
    )


def uniform_word(word):
    return high_half(word).float() * 65536.0 + (word & 65535).float()


def initial_noise(seed, device, *, shape=SHAPE, dtype=torch.float16, block_offset=0):
    count = prod(shape)
    threads = min(A100_THREADS, (count + 255) // 256 * 256)
    indices = torch.arange(count, dtype=torch.int32, device=device)
    group = torch.div(indices, threads, rounding_mode="floor")
    # CUDA interleaves four Philox outputs across all virtual threads.
    lane = group & 3
    c2 = indices - group * threads
    # Each Philox block produces four values per thread.
    c0 = (group >> 2) + block_offset
    c1 = c3 = torch.zeros_like(c2)
    k0 = torch.full_like(c2, signed_word(seed & WORD_MASK))
    k1 = torch.full_like(c2, signed_word((seed >> 32) & WORD_MASK))
    for _ in range(10):
        hi0, lo0 = multiply_words(c0, 0xD2511F53)
        hi1, lo1 = multiply_words(c2, 0xCD9E8D57)
        c0, c1, c2, c3 = hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0
        k0 = k0 + signed_word(0x9E3779B9)
        k1 = k1 + signed_word(0xBB67AE85)

    unit = 2**-32
    angle_unit = unit * 6.2831854820251465
    first_word = torch.where(lane < 2, c0, c2)
    second_word = torch.where(lane < 2, c1, c3)
    radius = torch.sqrt(torch.log(uniform_word(first_word) * unit + unit / 2) * -2.0)
    angle = uniform_word(second_word) * angle_unit + angle_unit / 2
    noise = torch.where((lane & 1) == 0, torch.sin(angle), torch.cos(angle)) * radius
    # Matching the archived expression keeps the sign of zero consistent.
    return (noise * 1.0 + 0.0).to(dtype).reshape(shape)
