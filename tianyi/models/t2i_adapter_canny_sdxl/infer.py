"""Generate an SDXL edit conditioned on the frozen source's Canny edges."""

from pathlib import Path

import torch
from diffusers import (
    AutoencoderKL,
    EulerAncestralDiscreteScheduler,
    StableDiffusionXLAdapterPipeline,
    T2IAdapter,
)
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.t2i_adapter_canny_sdxl.canny import canny_image


def load_pipeline(config, *, device="cuda:0"):
    base, vae = config["base"], config["vae"]
    adapter = T2IAdapter.from_pretrained(
        config["repo_id"],
        revision=config["revision"],
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    ).to(device)
    scheduler = EulerAncestralDiscreteScheduler.from_pretrained(
        base["repo_id"], revision=base["revision"], subfolder="scheduler"
    )
    vae = AutoencoderKL.from_pretrained(
        vae["repo_id"],
        revision=vae["revision"],
        torch_dtype=torch.float16,
        use_safetensors=True,
    ).to(device)
    pipe = StableDiffusionXLAdapterPipeline.from_pretrained(
        base["repo_id"],
        revision=base["revision"],
        adapter=adapter,
        vae=vae,
        scheduler=scheduler,
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    ).to(device)
    pipe.enable_xformers_memory_efficient_attention()
    return pipe


def edit(pipe, request, sampling, *, device="cuda:0"):
    with Image.open(request["image"]) as source:
        edges = canny_image(source.convert("RGB"))
    sample_image(pipe, request, sampling, edges, generator_device=device)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
