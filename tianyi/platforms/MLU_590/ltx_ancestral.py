"""Reconstruct the A100 noise sequence for ComfyUI's Euler ancestral CFG++ and LCM samplers."""

from functools import wraps

import torch
from comfy.k_diffusion import sampling

from tianyi.platforms.MLU_590.a100_noise import normal_noise


def install_sampler(draw_noise=normal_noise, *, lcm=False):
    sample = sampling.sample_lcm if lcm else sampling.sample_euler_ancestral_cfg_pp
    make_noise = sampling.default_noise_sampler

    def ancestral(x, seed):
        native = make_noise(x, seed=seed)
        offset = 0

        def draw(sigma, sigma_next):
            nonlocal offset
            native(sigma, sigma_next)
            noise, offset = draw_noise(seed, x.numel(), offset)
            return torch.from_numpy(noise).reshape_as(x).to(x.device)

        return draw

    @wraps(sample)
    def sample_with_noise(model, x, sigmas, *, extra_args, **kwargs):
        noise = ancestral(x, extra_args["seed"])
        return sample(
            model, x, sigmas, extra_args=extra_args, noise_sampler=noise, **kwargs
        )

    if lcm:
        sampling.sample_lcm = sample_with_noise
    else:
        sampling.sample_euler_ancestral_cfg_pp = sample_with_noise
