"""Initial FLUX noise for the UNO and USO pipelines."""

import math

import torch

from tianyi.platforms.MLU_590.a100_noise import normal_noise


def get_noise(num_samples, height, width, device, dtype, seed):
    # Only the initial draw has a private seed. VAE sampling uses the device stream.
    shape = (num_samples, 16, 2 * math.ceil(height / 16), 2 * math.ceil(width / 16))
    values, _ = normal_noise(seed, math.prod(shape))
    return torch.from_numpy(values).reshape(shape).to(device=device, dtype=dtype)
