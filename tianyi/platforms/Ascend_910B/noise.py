"""Approximate CUDA Philox normal draws with NumPy."""

import numpy as np


def philox_pair(seed, count):
    z = np.arange(count, dtype=np.uint64)
    x = y = w = np.zeros_like(z)
    mask = (1 << 32) - 1
    key_x, key_y = seed & mask, (seed >> 32) & mask
    for _ in range(10):
        left, right = x * 0xD2511F53, z * 0xCD9E8D57
        x, y = (right >> 32) ^ y ^ key_x, right & mask
        z, w = (left >> 32) ^ w ^ key_y, left & mask
        key_x = (key_x + 0x9E3779B9) & mask
        key_y = (key_y + 0xBB67AE85) & mask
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


def initial_noise(seed):
    import torch

    # SD 1.5 rounds the uniform draws to FP32 before the Box-Muller transform.
    x, y = philox_pair(seed, 4 * 64 * 64)
    u = (x + np.float32(0.5)) * np.float32(2**-32)
    angle = (y + np.float32(0.5)) * np.float32(2 * np.pi * 2**-32)
    noise = np.sqrt(-2 * np.log(u)) * np.sin(angle)
    return torch.from_numpy(noise.astype(np.float16)).reshape(1, 4, 64, 64)
