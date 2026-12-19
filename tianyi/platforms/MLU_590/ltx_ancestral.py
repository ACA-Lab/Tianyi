"""Reconstruct the A100 noise sequence for ComfyUI's stochastic video samplers."""

from functools import wraps

import torch
from comfy.k_diffusion import sampling

from tianyi.platforms.MLU_590.a100_noise import normal_noise


def install_sampler(draw_noise=normal_noise, *, name="sample_euler_ancestral_cfg_pp"):
    sample = getattr(sampling, name)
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

    setattr(sampling, name, sample_with_noise)


def install_flow_schedule():
    from comfy.model_sampling import CONST

    half_log_snr = sampling.sigma_to_half_log_snr

    def sigma_to_half_log_snr(sigma, model_sampling):
        if sigma.device.type == "mlu" and isinstance(model_sampling, CONST):
            return torch.log(sigma / (1 - sigma)).neg()
        return half_log_snr(sigma, model_sampling)

    sampling.sigma_to_half_log_snr = sigma_to_half_log_snr


def install_gguf_sampler(draw_noise=normal_noise):
    from tianyi.platforms.MLU_590.self_forcing import enable_reflection_pad

    install_flow_schedule()
    enable_reflection_pad()
    install_sampler(draw_noise)
