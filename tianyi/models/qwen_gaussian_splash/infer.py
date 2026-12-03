"""Repair a damaged perspective using a second view of the same scene."""

from pathlib import Path

from PIL import Image, ImageOps

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import load_lightning


def edit(pipe, request, sampling):
    images = []
    for path in request["image"]:
        with Image.open(path) as image:
            images.append(
                ImageOps.contain(
                    image.convert("RGB"), (768, 512), Image.Resampling.LANCZOS
                )
            )
    sample_image(pipe, request, sampling, images, generator_device="cpu")


if __name__ == "__main__":
    run_cli(
        load_lightning,
        edit,
        Path(__file__).with_name("config.json"),
        __doc__,
        image_count=2,
    )
