"""Edit a reference image with the Krea 2 identity LoRA and Qwen3-VL processor."""

from pathlib import Path

from PIL import Image, ImageOps

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.krea2_edit import load_pipeline


def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    sample_image(pipe, request, sampling, image, generator_device="cpu")


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
