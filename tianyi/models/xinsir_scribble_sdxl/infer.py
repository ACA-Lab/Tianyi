"""Generate an image from the frozen black-on-white scribble condition."""

from pathlib import Path

from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.sdxl_controlnet import load_archive_pipeline
from tianyi.models.xinsir_scribble_sdxl.scribble import scribble_condition

CONFIG = Path(__file__).with_name("config.json")


def generate(pipe, request, sampling):
    with Image.open(request["image"]) as reference:
        condition = scribble_condition(reference.convert("RGB"))
    sample_image(pipe, request, sampling, condition, generator_device="cpu")


if __name__ == "__main__":
    run_cli(load_archive_pipeline, generate, CONFIG, __doc__)
