"""Inpaint the full input canvas with the Diffusers SDXL 1.0 inpainting model."""

from pathlib import Path

import torch
from diffusers import AutoPipelineForInpainting
from PIL import Image

from tianyi.models.image_to_image import run_cli


def load_pipeline(config):
    return AutoPipelineForInpainting.from_pretrained(
        config["repo_id"],
        revision=config["revision"],
        variant="fp16",
        torch_dtype=torch.float16,
        use_safetensors=True,
        add_watermarker=False,
    ).to("cuda:0")


@torch.inference_mode()
def edit(pipe, request, sampling):
    with Image.open(request["image"]) as original:
        image = original.convert("RGB").resize((1024, 1024))
    mask = Image.new("L", image.size, 255)
    generator = torch.Generator("cuda:0").manual_seed(request["seed"])
    result = pipe(
        prompt=request["prompt"],
        image=image,
        mask_image=mask,
        generator=generator,
        **sampling,
    ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
