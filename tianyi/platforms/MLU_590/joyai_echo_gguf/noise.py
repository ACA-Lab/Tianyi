"""Draw video and audio noise in the storage order of the A100 sampler."""

import torch

from tianyi.platforms.MLU_590.a100_noise import normal_noise


class AudioVideoNoise:
    def __init__(self, seed):
        self.seed = seed
        self.offset = 0

    def sample(self, draw, *args, **kwargs):
        # Advance the device generator and preserve the sampler's current strides.
        template = draw(*args, **kwargs)
        values, self.offset = normal_noise(self.seed, template.numel(), self.offset)
        noise = torch.from_numpy(values).to(template.dtype)
        return noise.as_strided(template.shape, template.stride()).to(template.device)
