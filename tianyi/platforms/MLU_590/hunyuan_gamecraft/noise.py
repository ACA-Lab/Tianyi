"""Reproduce the two FP16 draws per GameCraft request."""

import torch

from tianyi.platforms.MLU_590.a100_noise import normal_noise


class Noise:
    def __init__(self, seed):
        self.seed = seed
        self.offset = 0

    def draw(self, reference):
        values, self.offset = normal_noise(self.seed, reference.numel(), self.offset)
        return (
            torch.from_numpy(values.astype("float16"))
            .reshape(reference.shape)
            .to(reference.device)
        )
