"""Image-to-image inference with Benjamin Paine's Diffusers SD 1.5 model."""

from pathlib import Path

import torch
from diffusers import StableDiffusionImg2ImgPipeline
from diffusers.utils import load_image

from tianyi.models.image_to_image import run_cli


def load_pipeline(config):
    return StableDiffusionImg2ImgPipeline.from_pretrained(
        config["repo_id"], revision=config["revision"], torch_dtype=torch.float16
    ).to("cuda:0")


@torch.inference_mode()
def edit(pipe, request, sampling):
    image = load_image(str(request["image"])).resize((768, 512))
    generator = torch.Generator("cuda:0").manual_seed(request["seed"])
    result = pipe(
        prompt=request["prompt"], image=image, generator=generator, **sampling
    ).images[0]
    path = Path(request["output"])
    path.parent.mkdir(parents=True, exist_ok=True)
    result.save(path)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
