"""Generate a base SDXL 0.9 latent and refine it with the matching checkpoint."""

from functools import partial
from pathlib import Path

import torch
from diffusers import StableDiffusionXLImg2ImgPipeline, StableDiffusionXLPipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli


def generate(base, refiner, *, prompt, generator, base_sampling, refiner_sampling):
    latents = base(
        prompt=prompt, generator=generator, output_type="latent", **base_sampling
    ).images
    refiner_generator = torch.Generator(device=generator.device).manual_seed(
        generator.initial_seed()
    )
    return refiner(
        prompt=prompt, image=latents, generator=refiner_generator, **refiner_sampling
    )


def load_pipeline(config, device="cuda:0"):
    torch.set_num_threads(4)
    options = {
        "torch_dtype": torch.float16,
        "variant": "fp16",
        "use_safetensors": True,
        "local_files_only": True,
    }
    base = StableDiffusionXLPipeline.from_pretrained(
        snapshot_download(**config["base"]), **options
    ).to(device)
    refiner = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        snapshot_download(**config["refiner"]), **options
    ).to(device)
    return partial(generate, base, refiner)


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
