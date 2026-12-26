"""Edit a reference image with the 72-pose Multi-Angles LoRA on FLUX.2-dev."""

from pathlib import Path

import torch
from diffusers import Flux2Pipeline
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import apply_lora


def load_pipeline(config, *, offload_device=None):
    torch.set_num_threads(4)
    pipe = Flux2Pipeline.from_pretrained(
        config["repo_id"], revision=config["revision"], torch_dtype=torch.bfloat16
    )
    apply_lora(pipe, config["lora"])
    offload = {"device": offload_device} if offload_device is not None else {}
    pipe.enable_sequential_cpu_offload(**offload)
    return pipe


def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB").resize((sampling["width"], sampling["height"]))
    sample_image(pipe, request, sampling, image, generator_device="cpu")


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
