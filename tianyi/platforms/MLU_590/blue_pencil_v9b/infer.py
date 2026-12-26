"""Generate a Blue Pencil v9b image on MLU590."""

from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.blue_pencil_v9b.infer import load_pipeline as load_blue_pencil

    torch.set_num_threads(4)
    return load_blue_pencil(config, device="mlu:0")


@torch.inference_mode()
def generate(pipe, prompt, *, seed, generator_device, **sampling):
    generator = torch.Generator(generator_device).manual_seed(seed)
    height = sampling["height"] // pipe.vae_scale_factor
    width = sampling["width"] // pipe.vae_scale_factor
    channels = pipe.unet.config.in_channels
    noise, offset = normal_noise(seed, channels * height * width)
    generator.set_offset(offset)
    latents = torch.from_numpy(noise.astype("float16")).reshape(
        1, channels, height, width
    )
    return pipe(
        prompt=prompt,
        generator=generator,
        latents=latents.to(generator_device),
        **sampling,
    ).images[0]


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).resolve().parents[3] / "models/blue_pencil_v9b/config.json",
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
