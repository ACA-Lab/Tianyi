"""Reconstruct JoyAI's initial diffusion noise without advancing the VAE generator."""

import math

import torch

from tianyi.platforms.MLU_590.a100_noise import normal_noise


def dedicated_noise(shape, *, generator, device, dtype):
    values, _ = normal_noise(
        generator.initial_seed(), math.prod(shape), positive_radius=True
    )
    return torch.from_numpy(values).reshape(shape).to(dtype).to(device)
