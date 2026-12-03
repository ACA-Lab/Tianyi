"""Generate images with SargeZT's SDXL ZoeDepth ControlNet."""

from pathlib import Path

import torch
from diffusers import ControlNetModel, StableDiffusionXLControlNetPipeline
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.sdxl_base import download_base


def load_pipeline(config):
    controlnet = ControlNetModel.from_pretrained(
        **config["controlnet"], torch_dtype=torch.float32, use_safetensors=True
    )
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
        download_base(),
        controlnet=controlnet,
        torch_dtype=torch.float32,
        local_files_only=True,
    ).to("cuda:0")
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    return pipe


def generate(pipe, request, sampling):
    with Image.open(request["image"]) as depth:
        sample_image(pipe, request, sampling, depth.convert("RGB"))


if __name__ == "__main__":
    run_cli(load_pipeline, generate, Path(__file__).with_name("config.json"), __doc__)
