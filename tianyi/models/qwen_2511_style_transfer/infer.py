"""Apply the style of the second image to the first image with Qwen Edit 2511."""

from functools import partial
from pathlib import Path

from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import EDIT_2511, load_single


def edit(pipe, request, sampling):
    content, reference = request["image"]
    with Image.open(content) as source, Image.open(reference) as style:
        images = [source.convert("RGB"), style.convert("RGB")]
    sample_image(pipe, request, sampling, images, generator_device="cpu")


if __name__ == "__main__":
    run_cli(
        partial(load_single, base=EDIT_2511, cpu_threads=None),
        edit,
        Path(__file__).with_name("config.json"),
        __doc__,
        image_count=2,
    )
