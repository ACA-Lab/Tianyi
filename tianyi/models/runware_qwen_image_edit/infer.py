"""Edit RGB images with Runware's original Qwen Image Edit snapshot."""

from pathlib import Path

import torch
from diffusers import QwenImageEditPipeline
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_encoder import load_encoder


def load_pipeline(config):
    repo = config["repo_id"]
    revision = config["revision"]
    encoder = load_encoder(repo, subfolder="text_encoder", revision=revision)
    pipe = QwenImageEditPipeline.from_pretrained(
        repo, revision=revision, torch_dtype=torch.bfloat16, text_encoder=encoder
    )
    pipe.enable_sequential_cpu_offload()
    return pipe


def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    sample_image(pipe, request, sampling, image)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
