"""Seed the VAE posterior and diffusion noise independently for each edit."""

import math

import torch

from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def noise_tensor(seed, shape, *, device, dtype, generator=None):
    values = normal(seed, math.prod(shape))
    return torch.from_numpy(values).reshape(shape).to(device=device, dtype=dtype)
