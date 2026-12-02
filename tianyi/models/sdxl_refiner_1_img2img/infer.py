"""Refine an RGB fixture directly with the SDXL 1.0 refiner."""

from pathlib import Path

import torch
from diffusers import StableDiffusionXLImg2ImgPipeline
from PIL import Image

from tianyi.models.image_to_image import run_cli


def load_pipeline(config):
    return StableDiffusionXLImg2ImgPipeline.from_pretrained(
        config["repo_id"],
        revision=config["revision"],
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    ).to("cuda:0")


@torch.inference_mode()
def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    generator = torch.Generator("cpu").manual_seed(request["seed"])
    result = pipe(
        prompt=request["prompt"], image=image, generator=generator, **sampling
    ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
