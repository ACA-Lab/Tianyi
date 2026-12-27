"""Per-token noise for DiGIT's single-sample decoding."""

import numpy as np
import torch

from tianyi.platforms.Ascend_910B.noise import philox_words


def sampling_noise(seed, steps, width, device):
    # Each token advances the CUDA counter once, even when top-p changes width.
    columns = np.broadcast_to(np.arange(width, dtype=np.uint64), (steps, width))
    counters = np.arange(steps, dtype=np.uint64)[:, None]
    words = philox_words(seed, columns, counters)[0]
    uniform = (words.astype(np.float32) + np.float32(0.5)) * np.float32(2**-32)
    eps = np.float32(2**-24)
    noise = np.where(uniform >= 1 - eps, eps, -np.log(uniform))
    return torch.from_numpy(noise).to(device)
