"""Use the same Philox stream for occupancy updates and diffusion noise."""

import numpy as np

from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.cuda_numpy_noise import philox_words


class Sampler:
    def __init__(self, seed):
        self.seed = seed
        self.offset = 0

    def draw(self, size, *, normal=False, bounds=None):
        if not 0 < size <= 108 * 2048:
            raise ValueError("Expected one A100 thread per sample")
        if normal:
            values, self.offset = normal_noise(self.seed, size, self.offset)
            return values
        words = philox_words(self.seed, self.offset // 4, size)[0]
        self.offset += 4
        if bounds is not None:
            low, high = bounds
            return (words % (high - low)).astype(np.int64) + low
        values = words.astype(np.float32) * np.float32(2**-32) + np.float32(2**-33)
        values[values == 1] = 0
        return values

    def replace(self, sample, **options):
        import torch

        # Keep the native draw so later MLU operations see the same RNG state.
        values = self.draw(sample.numel(), **options)
        return torch.from_numpy(values).view(sample.shape).to(sample.device)


sampler = Sampler(42)
