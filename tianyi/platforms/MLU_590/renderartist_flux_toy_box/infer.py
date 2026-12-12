"""Generate images with FLUX Toy Box v2 on MLU590."""

from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux_dev_lora import load_pipeline
from tianyi.platforms.MLU_590.sd_initial_noise import initial_latents

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/renderartist_flux_toy_box/config.json"
)


@torch.inference_mode()
def generate(pipe, prompt, *, seed, generator_device, **sampling):
    size = sampling["height"], sampling["width"]
    if size != (512, 512) or sampling["num_images_per_prompt"] != 1:
        raise ValueError("FLUX Toy Box v2 expects one 512 × 512 image per prompt")

    generator = torch.Generator(generator_device).manual_seed(seed)
    # FLUX packs each 2 × 2 latent patch into a single 64-channel token.
    shape = (1, 16, 64, 64)
    noise = initial_latents(
        generator.initial_seed(), generator.device, shape, dtype=torch.bfloat16
    )
    latents = pipe._pack_latents(noise, *shape)
    generator.set_offset(4)
    output = pipe(prompt=prompt, generator=generator, latents=latents, **sampling)
    return output.images[0]


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
