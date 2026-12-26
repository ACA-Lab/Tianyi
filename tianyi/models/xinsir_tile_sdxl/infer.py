"""Generate a 1024-pixel image from a low-resolution tile condition."""

from pathlib import Path

from diffusers.utils import load_image
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.sdxl_controlnet import load_archive_pipeline

CONFIG = Path(__file__).with_name("config.json")


def tile_condition(image):
    reference = image.resize((512, 512), Image.Resampling.BICUBIC)
    low = reference.resize((256, 256), Image.Resampling.BOX)
    return low.resize((512, 512), Image.Resampling.BICUBIC)


def generate(pipe, request, sampling):
    condition = tile_condition(load_image(str(request["image"])))
    sample_image(pipe, request, sampling, condition, generator_device="cpu")


if __name__ == "__main__":
    run_cli(load_archive_pipeline, generate, CONFIG, __doc__)
