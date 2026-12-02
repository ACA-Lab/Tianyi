"""Edit an RGB image with Qwen Edit 2511 Unblur Upscale."""

from functools import partial
from pathlib import Path

from PIL import Image, ImageFilter

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import EDIT_2511, load_single

load_pipeline = partial(load_single, base=EDIT_2511)


def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB").resize((512, 512))
    image = (
        image.resize((256, 256))
        .filter(ImageFilter.GaussianBlur(2.5))
        .resize((512, 512))
    )
    sample_image(pipe, request, sampling, image, generator_device="cpu")


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
