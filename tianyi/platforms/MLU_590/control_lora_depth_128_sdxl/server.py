"""Keep ComfyUI's CPU initial noise and match the FP32 Euler ancestral draws."""

import sys
from functools import wraps
from tempfile import TemporaryDirectory

import torch

from tianyi.platforms.MLU_590.philox_scalar import draw_noise


def prepare():
    import comfy.model_management as management
    from comfy.k_diffusion import sampling

    use_bf16 = management.should_use_bf16
    sampler = sampling.default_noise_sampler

    @wraps(use_bf16)
    def should_use_bf16(device=None, *args, **kwargs):
        target = device if device is not None else management.get_torch_device()
        if torch.device(target).type == "mlu":
            return torch.mlu.is_bf16_supported()
        return use_bf16(device, *args, **kwargs)

    @wraps(sampler)
    def ancestral(x, seed=None):
        native = sampler(x, seed=seed)
        step = 0

        def draw(sigma, sigma_next):
            nonlocal step
            native(sigma, sigma_next)
            noise = draw_noise(seed, step, x.numel())
            step += 1
            return torch.from_numpy(noise).reshape_as(x).to(x.device)

        return draw

    management.should_use_bf16 = should_use_bf16
    sampling.default_noise_sampler = ancestral


if __name__ == "__main__":
    from tianyi.platforms.MLU_590.comfy_z_image_server import run

    with TemporaryDirectory() as frontend:
        sys.argv.extend(("--front-end-root", frontend))
        run(prepare)
