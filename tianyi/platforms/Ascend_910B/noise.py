"""Approximate CUDA Philox normal draws with NumPy."""

import numpy as np


def _philox(seed, count, counter):
    return philox_words(seed, np.arange(count, dtype=np.uint64), counter)


def philox_words(seed, columns, counter):
    """Return Philox words for the requested CUDA thread indices."""
    z = np.asarray(columns, dtype=np.uint64)
    x = np.full_like(z, counter)
    y = w = np.zeros_like(z)
    mask = (1 << 32) - 1
    key_x, key_y = seed & mask, (seed >> 32) & mask
    for _ in range(10):
        left, right = x * 0xD2511F53, z * 0xCD9E8D57
        x, y = (right >> 32) ^ y ^ key_x, right & mask
        z, w = (left >> 32) ^ w ^ key_y, left & mask
        key_x = (key_x + 0x9E3779B9) & mask
        key_y = (key_y + 0xBB67AE85) & mask
    return x, y, z, w


def philox_pair(seed, count, counter=0):
    x, y, _, _ = _philox(seed, count, counter)
    # cuRAND rounds each unsigned word to float before scaling.
    return x.astype(np.float32), y.astype(np.float32)


def normal_noise(seed, count):
    x, y = philox_pair(seed, count)
    scale = np.float32(2**-32)
    turn = np.float32(2 * np.pi * 2**-32)
    uniform = (x.astype(np.float64) * scale + scale / 2).astype(np.float32)
    angle = (y.astype(np.float64) * turn + turn / 2).astype(np.float32)
    radius = np.sqrt(np.float32(-2) * np.log(uniform))
    return radius * np.sin(angle)


def initial_noise(seed, height=512, width=512):
    import torch

    shape = (1, 4, height // 8, width // 8)

    # SD 1.5 rounds the uniform draws to FP32 before the Box-Muller transform.
    x, y = philox_pair(seed, int(np.prod(shape)))
    u = (x + np.float32(0.5)) * np.float32(2**-32)
    angle = (y + np.float32(0.5)) * np.float32(2 * np.pi * 2**-32)
    noise = np.sqrt(-2 * np.log(u)) * np.sin(angle)
    return torch.from_numpy(noise.astype(np.float16)).reshape(shape)


def klein_latents(seed):
    import torch

    # A100 launches 108 SMs with 2048 threads each. Each thread draws four normals.
    threads = 108 * 2048
    shape = (1, 128, 64, 64)
    x, y, z, w = _philox(seed, threads, 0)

    def pair(a, b):
        u = (a.astype(np.float32) + np.float32(0.5)) * np.float32(2**-32)
        angle = (b.astype(np.float32) + np.float32(0.5)) * np.float32(
            2 * np.pi * 2**-32
        )
        radius = np.sqrt(-2 * np.log(u))
        return radius * np.sin(angle), radius * np.cos(angle)

    values = np.concatenate((*pair(x, y), *pair(z, w)))[: np.prod(shape)]
    return torch.from_numpy(values.reshape(shape)).bfloat16()
