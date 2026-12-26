"""Upscale a source image fourfold with the Stable Diffusion x4 pipeline."""

from pathlib import Path

import torch
from diffusers import StableDiffusionUpscalePipeline
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    return StableDiffusionUpscalePipeline.from_pretrained(
        config["repo_id"],
        revision=config["revision"],
        torch_dtype=torch.float16,
        safety_checker=None,
    ).to(device)


def upscale(pipe, request, sampling, *, generator_device="cuda:0"):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB").resize((128, 128), Image.Resampling.LANCZOS)
    sample_image(pipe, request, sampling, image, generator_device=generator_device)


if __name__ == "__main__":
    run_cli(load_pipeline, upscale, Path(__file__).with_name("config.json"), __doc__)
