"""Run the RouWei Euler ancestral sampler on MLU590."""

from functools import wraps
from itertools import count
from unittest.mock import patch

import torch

from tianyi.platforms.MLU_590.comfy_sdxl import install_operators, with_unet_convolution
from tianyi.platforms.MLU_590.comfy_z_image_server import run
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise


def prepare():
    from comfy.k_diffusion import sampling

    install_operators()
    native_sampler = sampling.default_noise_sampler
    sample = with_unet_convolution(sampling.sample_euler_ancestral)

    def noise_sampler(x, seed):
        native = native_sampler(x, seed=seed)
        steps = count()

        def draw(sigma, sigma_next):
            # Advance ComfyUI's generator before substituting the Philox draw.
            native(sigma, sigma_next)
            noise = normal_noise(seed, next(steps), x.numel(), round_words=True)
            return torch.from_numpy(noise).reshape_as(x).to(x.device)

        return draw

    @wraps(sample)
    def ancestral(*args, **kwargs):
        with patch.object(sampling, "default_noise_sampler", noise_sampler):
            return sample(*args, **kwargs)

    sampling.sample_euler_ancestral = ancestral


if __name__ == "__main__":
    run(prepare)
