"""Reproduce the archived PRX initial-noise path on MLU590."""

import struct

import torch

SHAPE = (1, 16, 128, 128)
NUM_VALUES = 16 * 128 * 128
# The A100 launch uses 108 SMs, eight blocks per SM and 256 threads per block.
CUDA_STRIDE = 108 * 8 * 256


def signed_word(word):
    return word if word < 2**31 else word - 2**32


def float32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def upper_16(word):
    return (word >> 16) & 65535


def word_product(a, b):
    a_low, a_high = a & 65535, upper_16(a)
    b_low, b_high = b & 65535, upper_16(b)
    low = a_low * b_low
    middle = a_high * b_low + upper_16(low)
    cross = a_low * b_high + (middle & 65535)
    high = a_high * b_high + upper_16(middle) + upper_16(cross)
    return high, ((cross & 65535) << 16) | (low & 65535)


def philox_pair(subsequence, seed):
    zero = torch.zeros_like(subsequence)
    c0, c1, c2, c3 = zero, zero, subsequence, zero
    k0 = torch.full_like(subsequence, signed_word(seed & 0xFFFFFFFF))
    k1 = torch.full_like(subsequence, signed_word(seed >> 32))
    major0 = torch.full_like(subsequence, signed_word(0xD2511F53))
    major1 = torch.full_like(subsequence, signed_word(0xCD9E8D57))
    for index in range(10):
        high0, low0 = word_product(c0, major0)
        high1, low1 = word_product(c2, major1)
        c0, c1, c2, c3 = high1 ^ c1 ^ k0, low1, high0 ^ c3 ^ k1, low0
        if index < 9:
            k0 = k0 + signed_word(0x9E3779B9)
            k1 = k1 + signed_word(0xBB67AE85)
    return c0, c1


def unsigned_float(word):
    return upper_16(word).float() * 65536.0 + (word & 65535).float()


def initial_latents(seed, device):
    index = torch.arange(NUM_VALUES, dtype=torch.int32, device=device)
    # This shape uses only the first two normal samples from each Philox pair.
    second = index >= CUDA_STRIDE
    subsequence = index - second.to(torch.int32) * CUDA_STRIDE
    first_word, second_word = philox_pair(subsequence, seed)
    inverse = float32(2.3283064e-10)
    angle_scale = float32(inverse * float32(6.2831855))
    u = unsigned_float(first_word) * inverse + float32(inverse / 2.0)
    angle = unsigned_float(second_word) * angle_scale + float32(angle_scale / 2.0)
    radius = torch.sqrt(torch.log(u) * -2.0)
    result = torch.where(second, torch.cos(angle), torch.sin(angle)) * radius
    return (result * 1.0 + 0.0).to(torch.bfloat16).reshape(SHAPE)
