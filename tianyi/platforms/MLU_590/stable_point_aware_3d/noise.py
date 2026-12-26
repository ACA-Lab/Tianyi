"""Sample the initial point cloud and DDIM noise in A100 draw order."""

import math

import torch

from tianyi.platforms.MLU_590.a100_noise import normal_noise


class PointNoise:
    def __init__(self):
        self.seed = torch.mlu.initial_seed()
        self.offset = 0

    def __call__(self, shape, device):
        values, self.offset = normal_noise(self.seed, math.prod(shape), self.offset)
        values += 0.0  # The zero mean also sets the sign of zero.
        return torch.from_numpy(values).view(shape).to(device)
