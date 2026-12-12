"""Generate images with Fluently XL Final on MLU590."""

import sys
from math import prod
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/fluently_xl_final/config.json"


def load_pipeline(config):
    sys.modules.update(deepspeed=None, xformers=None, transformer_engine=None)
    from tianyi.models.stable_diffusion_xl import load_pipeline as load_sdxl

    set_precision()
    return load_sdxl(config, device="mlu:0")


@torch.inference_mode()
def generate(pipe, prompt, *, seed, generator_device, **sampling):
    from diffusers.schedulers import scheduling_euler_ancestral_discrete as euler

    # Counter zero initializes the latents. Euler ancestral draws once per step.
    counter = 0

    def draw(shape, generator=None, device=None, dtype=None, layout=None):
        nonlocal counter
        values = normal_noise(seed % 2**64, counter, prod(shape))
        counter += 1
        return torch.from_numpy(values.reshape(shape)).to(device=device, dtype=dtype)

    scale = pipe.vae_scale_factor
    shape = (1, 4, sampling["height"] // scale, sampling["width"] // scale)
    latents = draw(shape, device=generator_device, dtype=pipe.unet.dtype)
    with patch.object(euler, "randn_tensor", draw):
        return pipe(prompt=prompt, latents=latents, **sampling).images[0]


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
