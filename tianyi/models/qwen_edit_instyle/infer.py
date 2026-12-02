"""Edit an image with Qwen Image Edit InStyle."""

from pathlib import Path

from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import load_original as load_pipeline


def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB").crop((875, 400, 2015, 1570))
        image = image.resize((512, 512), Image.Resampling.LANCZOS)
    request = {
        **request,
        "prompt": "Make an image in this style of " + request["prompt"],
    }
    sample_image(pipe, request, sampling, image, generator_device="cpu")


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
