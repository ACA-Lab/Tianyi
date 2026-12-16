"""Approximate CUDA Philox normal draws with NumPy."""

import numpy as np


def philox_words(seed, counter, threads):
    x = np.full(threads, counter, dtype=np.uint64)
    y = w = np.zeros(threads, dtype=np.uint64)
    z = np.arange(threads, dtype=np.uint64)
    mask = (1 << 32) - 1
    key_x, key_y = seed & mask, (seed >> 32) & mask
    for _ in range(10):
        left, right = x * 0xD2511F53, z * 0xCD9E8D57
        x, y = (right >> 32) ^ y ^ key_x, right & mask
        z, w = (left >> 32) ^ w ^ key_y, left & mask
        key_x = (key_x + 0x9E3779B9) & mask
        key_y = (key_y + 0xBB67AE85) & mask
    return x, y, z, w


def philox_pair(seed, counter, threads):
    return philox_words(seed, counter, threads)[:2]


def _normal_pair(x, y, round_words, count):
    if round_words:
        # cuRAND converts each unsigned word to float before scaling.
        x, y = x.astype(np.float32), y.astype(np.float32)
    scale = np.float32(2**-32)
    turn = np.float32(2 * np.pi * 2**-32)
    uniform = (x.astype(np.float64) * scale + scale / 2).astype(np.float32)
    angle = (y.astype(np.float64) * turn + turn / 2).astype(np.float32)
    radius = np.sqrt(np.float32(-2) * np.log(uniform))
    noise = radius * np.sin(angle)
    if count > len(x):
        noise = np.concatenate((noise, radius * np.cos(angle)))
    return noise[:count]


def normal_noise(seed, counter, count, *, round_words=False):
    threads = min(((count + 255) // 256) * 256, 108 * 2048)
    if count <= 2 * threads:
        x, y = philox_pair(seed, counter, threads)
        return _normal_pair(x, y, round_words, count)

    # Large Klein latents also consume the second pair from each thread.
    noise = np.empty(count, dtype=np.float32)
    for start in range(0, count, 4 * threads):
        x, y, z, w = philox_words(seed, counter, threads)
        for offset, a, b in ((start, x, y), (start + 2 * threads, z, w)):
            if offset >= count:
                break
            block = noise[offset : offset + 2 * threads]
            block[:] = _normal_pair(a, b, round_words, len(block))
        counter += 1
    return noise
