"""Generate an image with Dreambox Mix on MLU590."""

from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.dreambox_mix.infer import load_pipeline as load_dreambox

    return load_dreambox(config, device="mlu:0")


@torch.inference_mode()
def generate(pipe, prompt, *, seed, generator_device, **sampling):
    height = sampling["height"] // pipe.vae_scale_factor
    width = sampling["width"] // pipe.vae_scale_factor
    channels = pipe.unet.config.in_channels
    noise, _ = normal_noise(seed, channels * height * width)
    latents = torch.from_numpy(noise).half().reshape(1, channels, height, width)
    return pipe(
        prompt=prompt,
        generator=torch.Generator("cpu").manual_seed(seed),
        latents=latents.to(generator_device),
        **sampling,
    ).images[0]


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).resolve().parents[3] / "models/dreambox_mix/config.json",
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
