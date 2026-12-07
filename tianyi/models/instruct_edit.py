"""Load InstructPix2Pix and apply instruction-guided RGB edits."""

from pathlib import Path

import torch
from diffusers import (
    EulerAncestralDiscreteScheduler,
    StableDiffusionInstructPix2PixPipeline,
)
from PIL import Image, ImageOps


def load_pipeline(config, *, device="cuda:0"):
    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        config["repo_id"],
        revision=config["revision"],
        torch_dtype=torch.float16,
        safety_checker=None,
        **config.get("loader_options", {}),
    ).to(device)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    return pipe


@torch.inference_mode()
def edit(pipe, request, sampling, *, size=None, transpose_exif=False, device="cuda:0"):
    with Image.open(request["image"]) as original:
        image = (
            ImageOps.exif_transpose(original) if transpose_exif else original
        ).convert("RGB")
    if size is not None:
        image = image.resize(size)
    generator = torch.Generator(device).manual_seed(request["seed"])
    result = pipe(
        prompt=request["prompt"], image=image, generator=generator, **sampling
    ).images[0]
    path = Path(request["output"])
    path.parent.mkdir(parents=True, exist_ok=True)
    result.save(path)
