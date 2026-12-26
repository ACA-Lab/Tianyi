"""Approximate CUDA Philox normal draws with NumPy."""

import numpy as np


def normal_noise(seed, count):
    """Use the first normal draw of each Philox subsequence for a short latent."""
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
    x, y = x.astype(np.float32), y.astype(np.float32)
    scale = np.float32(2**-32)
    turn = np.float32(2 * np.pi * 2**-32)
    uniform = (x.astype(np.float64) * scale + scale / 2).astype(np.float32)
    angle = (y.astype(np.float64) * turn + turn / 2).astype(np.float32)
    radius = np.sqrt(np.float32(-2) * np.log(uniform))
    return radius * np.sin(angle)
