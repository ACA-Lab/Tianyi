"""Edit a 768-pixel image with the Diffusers SDXL InstructPix2Pix checkpoint."""

from pathlib import Path

import torch
from diffusers import StableDiffusionXLInstructPix2PixPipeline
from PIL import Image

from tianyi.models.image_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    return StableDiffusionXLInstructPix2PixPipeline.from_pretrained(
        config["repo_id"], revision=config["revision"], torch_dtype=torch.float16
    ).to(device)


@torch.inference_mode()
def edit(pipe, request, sampling, *, generator_device="cuda:0"):
    with Image.open(request["image"]) as original:
        image = original.convert("RGB").resize((sampling["width"], sampling["height"]))
    generator = torch.Generator(generator_device).manual_seed(request["seed"])
    result = pipe(
        prompt=request["prompt"], image=image, generator=generator, **sampling
    ).images[0]
    path = Path(request["output"])
    path.parent.mkdir(parents=True, exist_ok=True)
    result.save(path)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
