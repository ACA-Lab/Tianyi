"""Extract clothing from a reference image with the FLUX.2 Klein tryoff adapter."""

from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import apply_lora


def load_pipeline(config, *, device="cuda:0"):
    pipe = Flux2KleinPipeline.from_pretrained(
        config["repo_id"],
        revision=config["revision"],
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=False,
    ).to(device)
    lora = config["lora"]
    apply_lora(pipe, lora)
    pipe.fuse_lora(adapter_names=[lora["adapter_name"]], lora_scale=lora["weight"])
    return pipe


def edit(pipe, request, sampling, *, generator_device="cuda:0"):
    request = {**request, "prompt": "TRYOFF " + request["prompt"]}
    with Image.open(request["image"]) as image:
        sample_image(pipe, request, sampling, image, generator_device=generator_device)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
