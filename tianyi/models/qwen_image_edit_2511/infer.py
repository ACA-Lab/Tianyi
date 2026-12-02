"""Edit a single RGB reference image with Qwen Image Edit 2511."""

from pathlib import Path

import torch
from diffusers import QwenImageEditPlusPipeline
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli


def load_pipeline(config):
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        config["repo_id"],
        revision=config["revision"],
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
    )
    pipe.enable_sequential_cpu_offload()
    return pipe


def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    sample_image(pipe, request, sampling, [image], generator_device="cpu")


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
