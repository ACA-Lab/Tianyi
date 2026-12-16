"""Recreate the BF16 video latent drawn from the independent A100 generator."""

import math

import torch

from tianyi.platforms.MLU_590.a100_noise import normal_noise


def initial(seed, shape, device):
    values, _ = normal_noise(seed, math.prod(shape))
    return torch.from_numpy(values).reshape(shape).bfloat16().to(device)
