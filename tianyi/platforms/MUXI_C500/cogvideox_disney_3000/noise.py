"""Reproduce the CUDA launch order used for the first CogVideoX noise draw."""

import math

import torch


def _rshift(word, bits):
    return (word >> bits) & ((1 << (32 - bits)) - 1)


def _product(word, multiplier):
    low, high = word & 65535, _rshift(word, 16)
    mul_low, mul_high = multiplier & 65535, multiplier >> 16
    bottom = low * mul_low
    middle = high * mul_low + _rshift(bottom, 16)
    top = low * mul_high + (middle & 65535)
    return (
        high * mul_high + _rshift(middle, 16) + _rshift(top, 16),
        ((top & 65535) << 16) | (bottom & 65535),
    )


def _as_float(word):
    return _rshift(word, 16).float() * 65536.0 + (word & 65535).float()


def first_noise(seed, shape, dtype, device):
    # The A100 sampler assigns 2,048 positions to each of 108 SMs.
    positions = torch.arange(math.prod(shape), dtype=torch.int32, device=device)
    lane = positions // (108 * 2048)
    subsequence = positions % (108 * 2048)
    zero = torch.zeros_like(positions)
    word0, word1, word2, word3 = zero, zero, subsequence, zero
    low_seed = seed & 0xFFFFFFFF
    high_seed = seed >> 32
    key0 = torch.full_like(zero, low_seed - 2**32 if low_seed >= 2**31 else low_seed)
    key1 = torch.full_like(zero, high_seed - 2**32 if high_seed >= 2**31 else high_seed)
    for _ in range(10):
        high0, low0 = _product(word0, 0xD2511F53)
        high1, low1 = _product(word2, 0xCD9E8D57)
        word0, word1, word2, word3 = (
            high1 ^ word1 ^ key0,
            low1,
            high0 ^ word3 ^ key1,
            low0,
        )
        key0 -= 0x61C88647
        key1 -= 0x4498517B

    x = torch.where(lane < 2, word0, word2)
    y = torch.where(lane < 2, word1, word3)
    scale = 2**-32
    radians = 6.2831854820251465 * scale
    radius = torch.sqrt(torch.log(_as_float(x) * scale + scale / 2) * -2.0)
    angle = _as_float(y) * radians + radians / 2
    draw = torch.where((lane & 1) == 0, torch.sin(angle), torch.cos(angle)) * radius
    return (draw + 0.0).to(dtype).reshape(shape)
