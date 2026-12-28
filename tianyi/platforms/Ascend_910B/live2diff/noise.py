"""Share the seeded A100 noise stream across frame and depth encoders."""

import math

import torch

from tianyi.platforms.Ascend_910B.noise import sfu_noise


class StreamNoise:
    def __init__(self, seed):
        self.generator = torch.Generator().manual_seed(seed)
        self.counter = 0

    def normal_like(self, latent):
        values = sfu_noise(
            latent.shape,
            generator=self.generator,
            device=latent.device,
            dtype=latent.dtype,
            counter=self.counter,
        )
        self.counter += math.ceil(latent.numel() / (4 * 108 * 2048))
        return values

    def sample(self, encoded):
        dist = encoded.latent_dist
        return dist.mean + dist.std * self.normal_like(dist.mean)
