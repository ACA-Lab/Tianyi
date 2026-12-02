"""Load the BF16 FLUX.2 Klein pipeline and edit a single native reference image."""

import torch
from diffusers import Flux2KleinPipeline
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image


def load_pipeline(config):
    pipe = Flux2KleinPipeline.from_pretrained(
        config["repo_id"], revision=config["revision"], torch_dtype=torch.bfloat16
    )
    pipe.enable_model_cpu_offload()
    return pipe


def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    sample_image(pipe, request, sampling, [image])
