"""Edit an image with Qwen Image Edit 2509 Light Restoration."""

from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import load_light_restoration as load_pipeline


def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        image = ImageOps.contain(
            source.convert("RGB"), (512, 512), Image.Resampling.LANCZOS
        )
    image = ImageEnhance.Contrast(image).enhance(1.8)
    sample_image(pipe, request, sampling, [image], generator_device="cpu")


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
