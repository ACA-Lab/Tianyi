"""Edit an image with the GLM-Image vision-language pipeline."""

from pathlib import Path

import torch
from diffusers.pipelines.glm_image import GlmImagePipeline
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.image_to_image import run_cli


def load_pipeline(config):
    checkpoint = snapshot_download(**config["checkpoint"])
    return GlmImagePipeline.from_pretrained(
        checkpoint,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        local_files_only=True,
    )


@torch.inference_mode()
def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        reference = source.convert("RGB")
    generator = torch.Generator("cuda:0").manual_seed(request["seed"])
    image = pipe(
        prompt=request["prompt"],
        image=[reference],
        generator=generator,
        **sampling,
    ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
