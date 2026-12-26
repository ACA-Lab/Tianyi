"""Edit a source image and instruction with JoyAI Image Edit."""

from pathlib import Path

import torch
from diffusers import JoyImageEditPipeline
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli


def load_pipeline(config):
    pipeline = JoyImageEditPipeline.from_pretrained(
        config["repo_id"], revision=config["revision"]
    )
    pipeline.to(torch.bfloat16)
    pipeline.enable_model_cpu_offload(gpu_id=0)
    return pipeline


def edit(pipeline, request, sampling, *, generator_device="cuda:0"):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    sample_image(pipeline, request, sampling, image, generator_device=generator_device)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
