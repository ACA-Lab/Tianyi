"""Generate images with the MMD V1-18 Model Merge Alpha checkpoint on MLU590."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/mmd_v1_18_alpha/config.json"


@torch.inference_mode()
def generate(pipe, prompt, *, seed, generator_device, **sampling):
    height = sampling["height"] // pipe.vae_scale_factor
    width = sampling["width"] // pipe.vae_scale_factor
    noise, _ = normal_noise(seed, 4 * height * width)
    latents = torch.from_numpy(noise).reshape(1, 4, height, width).to("mlu:0")
    generator = torch.Generator(device=generator_device).manual_seed(seed)
    return pipe(prompt=prompt, latents=latents, generator=generator, **sampling).images[
        0
    ]


if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.mmd_v1_18_alpha.infer import load_pipeline

    run_cli(
        partial(load_pipeline, device="mlu:0"),
        CONFIG,
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "cpu"},
    )
