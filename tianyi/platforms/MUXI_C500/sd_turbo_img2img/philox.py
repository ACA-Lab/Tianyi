"""Reproduce the CUDA normal draw used for a single 512×512 SD-Turbo image."""

import numpy as np


def latent_noise(seed, offset):
    # The CUDA launch uses one output per thread from the first Box–Muller lane.
    count = 4 * 64 * 64
    x = np.full(count, offset // 4, dtype=np.uint64)
    y = np.zeros(count, dtype=np.uint64)
    z = np.arange(count, dtype=np.uint64)
    w = np.zeros(count, dtype=np.uint64)
    mask = (1 << 32) - 1
    key0, key1 = seed & mask, seed >> 32
    for _ in range(10):
        left, right = x * 0xD2511F53, z * 0xCD9E8D57
        x, y = (right >> 32) ^ y ^ key0, right & mask
        z, w = (left >> 32) ^ w ^ key1, left & mask
        key0 = (key0 + 0x9E3779B9) & mask
        key1 = (key1 + 0xBB67AE85) & mask

    scalar = np.float32(2**-32)
    turn = np.float32(2 * np.pi * 2**-32)
    uniform = (x.astype(np.float64) * scalar + scalar / 2).astype(np.float32)
    angle = (y.astype(np.float64) * turn + turn / 2).astype(np.float32)
    radius = np.sqrt(np.float32(-2) * np.log(uniform))
    return (radius * np.sin(angle)).reshape(1, 4, 64, 64)
