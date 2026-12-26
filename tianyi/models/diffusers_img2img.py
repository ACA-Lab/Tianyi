"""Load a Diffusers image-to-image snapshot and sample resized RGB inputs."""

from pathlib import Path

import torch
from diffusers.utils import load_image


def load_pipeline(config, *, device="cuda:0"):
    from diffusers import AutoPipelineForImage2Image

    return AutoPipelineForImage2Image.from_pretrained(
        config["repo_id"],
        revision=config["revision"],
        torch_dtype=torch.float16,
        **config.get("loader_options", {}),
    ).to(device)


def edit_resized(pipe, request, sampling, *, size, generator_device="cuda:0"):
    image = load_image(str(request["image"])).resize(size)
    sample_image(pipe, request, sampling, image, generator_device=generator_device)


@torch.inference_mode()
def sample_image(pipe, request, sampling, image, *, generator_device="cuda:0"):
    generator = torch.Generator(generator_device).manual_seed(request["seed"])
    result = pipe(
        prompt=request["prompt"], image=image, generator=generator, **sampling
    ).images[0]
    path = Path(request["output"])
    path.parent.mkdir(parents=True, exist_ok=True)
    result.save(path)
