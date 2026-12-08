"""Load an LCM image editor and resize its RGB input with Lanczos."""

import torch
from diffusers import LCMScheduler, StableDiffusionXLImg2ImgPipeline
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image


def load_sdxl(base, **components):
    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        base,
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
        add_watermarker=False,
        **components,
    )
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    return pipe


def edit(pipe, request, sampling, *, size, generator_device="cuda:0"):
    with Image.open(request["image"]) as original:
        image = original.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    sample_image(pipe, request, sampling, image, generator_device=generator_device)
