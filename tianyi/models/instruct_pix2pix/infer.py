"""Edit a source image with the original InstructPix2Pix checkpoint."""

from pathlib import Path

import torch
from diffusers import (
    EulerAncestralDiscreteScheduler,
    StableDiffusionInstructPix2PixPipeline,
)
from PIL import Image

from tianyi.models.image_to_image import run_cli


def load_pipeline(config):
    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        config["repo_id"],
        revision=config["revision"],
        torch_dtype=torch.float16,
        safety_checker=None,
    ).to("cuda:0")
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    return pipe


@torch.inference_mode()
def edit(pipe, request, sampling):
    with Image.open(request["image"]) as original:
        image = original.convert("RGB")
    generator = torch.Generator("cuda:0").manual_seed(request["seed"])
    result = pipe(
        prompt=request["prompt"], image=image, generator=generator, **sampling
    ).images[0]
    path = Path(request["output"])
    path.parent.mkdir(parents=True, exist_ok=True)
    result.save(path)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
