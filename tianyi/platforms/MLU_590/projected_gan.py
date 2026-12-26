"""Replay the initial Projected GAN latent while keeping native layer noise."""

import torch

from tianyi.models.projected_gan import run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision


def latent(seed, native):
    noise = normal_noise(seed, 0, native.numel())
    return torch.from_numpy(noise).reshape_as(native).to(native.device)


def run(config):
    set_precision()
    run_cli(config, device="mlu:0", latent=latent)
