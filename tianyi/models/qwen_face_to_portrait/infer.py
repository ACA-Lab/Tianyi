"""Edit a fixed reference crop with the Qwen face-to-portrait adapter."""

from pathlib import Path

from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import load_original


def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        photo = source.convert("RGB").resize((512, 512))
    reference = photo.crop((125, 65, 385, 335)).resize((512, 512))
    sample_image(pipe, request, sampling, reference, generator_device="cpu")


if __name__ == "__main__":
    run_cli(load_original, edit, Path(__file__).with_name("config.json"), __doc__)
