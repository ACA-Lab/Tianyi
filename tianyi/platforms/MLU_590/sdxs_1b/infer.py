"""Generate a portrait-format image with SDXS-1B on MLU590."""

from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.group_norm import use_centered_group_norm
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.sdxs_1b.infer import load_pipeline as load_sdxs

    pipe = load_sdxs(config, device="mlu:0")
    use_centered_group_norm(pipe.unet)
    use_centered_group_norm(pipe.vae)
    return pipe


def generate(pipe, prompt, *, seed, **sampling):
    height = sampling["height"] // pipe.vae_scale_factor
    width = sampling["width"] // pipe.vae_scale_factor
    channels = pipe.unet.config.in_channels
    noise, _ = normal_noise(seed, channels * height * width)
    latents = torch.from_numpy(noise).half().reshape(1, channels, height, width)
    return pipe(prompt=prompt, latents=latents.to(pipe.device), **sampling).images[0]


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).resolve().parents[3] / "models/sdxs_1b/config.json",
        __doc__,
        generate=generate,
    )
