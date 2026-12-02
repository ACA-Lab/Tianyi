"""Run the 768 × 512 SD 1.5 image-to-image benchmark protocol."""

from functools import partial

import torch
from diffusers import StableDiffusionImg2ImgPipeline

from tianyi.models.diffusers_img2img import edit_resized


def load_pipeline(config):
    return StableDiffusionImg2ImgPipeline.from_pretrained(
        config["repo_id"],
        revision=config["revision"],
        torch_dtype=torch.float16,
        **config.get("loader_options", {}),
    ).to("cuda:0")


edit = partial(edit_resized, size=(768, 512))
