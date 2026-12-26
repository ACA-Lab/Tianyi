"""Approximate CUDA Philox normal draws with NumPy."""

import numpy as np


def philox_words(seed, counter, threads):
    return philox_subsequences(seed, counter, np.arange(threads, dtype=np.uint64))


def philox_subsequences(seed, counter, indices):
    """Generate four words for each selected CUDA thread."""
    z = np.asarray(indices, dtype=np.uint64)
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


def sine(words, *, integer_bins=False, cosine=False):
    # Round the quarter turn down to FP32 before reflecting odd quadrants.
    step = np.float32(2 * np.pi / (1 << 32))
    phase = ((words.astype(np.float32).astype(np.float64) + 0.5) * float(step)).astype(
        np.float32
    )
    turns = phase.astype(np.float64) * float(np.float32(2 / np.pi))
    rounded = turns.astype(np.float32)
    rounded = np.where(rounded > turns, np.nextafter(rounded, np.float32(0)), rounded)
    unit = 1 << 23
    index = (rounded * unit).astype(np.int64) + cosine * unit
    fraction = np.where(index & unit, ~index, index) & (unit - 1)
    angle = fraction * np.pi / (2 * unit)
    sign = np.where(index & (2 * unit), -1.0, 1.0)

    # The first interval uses a separate cubic near zero.
    width = np.pi / 128
    # Control-LoRA uses the high bits directly at exact interval boundaries.
    interval = fraction >> 17 if integer_bins else np.floor(angle / width)
    center = (interval + 0.5) * width
    z = angle - center
    correction = (z**3 - 0.75 * (width / 2) ** 2 * z) * np.cos(center) / 6
    c = np.sqrt(3.0) / 2
    t = (1 + c) * (angle / width) - c
    first = width**3 * (4 * t**3 - 3 * t) / (24 * (1 + c) ** 3)
    if integer_bins:
        first[fraction == 0] = 0.0
    return ((np.sin(angle) + np.where(angle < width, first, correction)) * sign).astype(
        np.float32
    )
