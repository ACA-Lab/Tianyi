"""Reproduce the 64-value CUDA draws used by NextStep’s flow head."""

import numpy as np

from tianyi.platforms.MLU_590.a100_noise import multiply_add, radius, trig
from tianyi.platforms.MLU_590.cuda_numpy_noise import philox_subsequences


def flow_noise(seed, draws):
    # Every call starts a new counter and takes the first value from each thread.
    counters = np.arange(draws, dtype=np.uint64)[:, None]
    threads = np.broadcast_to(np.arange(64, dtype=np.uint64), (draws, 64))
    x, y, _, _ = philox_subsequences(seed, counters, threads)
    scale = np.float32(2**-32)
    turn = np.float32(2 * np.pi * 2**-32)
    lengths = radius(x.astype(np.float32) * scale + scale * 0.5)
    angles = multiply_add(y.astype(np.float32), turn, turn * 0.5)
    # The CUDA normal kernel adds a zero mean, which clears negative zeros.
    noise = lengths * trig("sin", angles) + np.float32(0)
    return noise.reshape(draws, 1, 64)
