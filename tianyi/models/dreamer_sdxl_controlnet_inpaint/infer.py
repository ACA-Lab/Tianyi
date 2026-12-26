"""Edit an RGB fixture with Dreamer SDXL ControlNet."""

from pathlib import Path

import torch
from diffusers import ControlNetModel, StableDiffusionXLControlNetPipeline
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    options = {"torch_dtype": torch.float16, "variant": "fp16", "use_safetensors": True}
    adapter = config["controlnet"]
    control = ControlNetModel.from_pretrained(
        adapter["repo_id"],
        revision=adapter["revision"],
        subfolder=adapter["subfolder"],
        **options,
    )
    base = config["base"]
    return StableDiffusionXLControlNetPipeline.from_pretrained(
        base["repo_id"], revision=base["revision"], controlnet=control, **options
    ).to(device)


def edit(pipe, request, sampling, *, generator_device="cuda:0"):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    sample_image(pipe, request, sampling, image, generator_device=generator_device)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
