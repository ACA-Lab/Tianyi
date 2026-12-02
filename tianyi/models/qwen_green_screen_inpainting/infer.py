"""Pass the full-frame green edit region to the Ostris inpainting LoRA."""

from pathlib import Path

from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import load_original


def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        green = Image.new("RGB", source.size, (0, 255, 0))
    condition = green.resize(
        (sampling["width"], sampling["height"]), Image.Resampling.LANCZOS
    )
    sample_image(pipe, request, sampling, condition, generator_device="cpu")


if __name__ == "__main__":
    run_cli(load_original, edit, Path(__file__).with_name("config.json"), __doc__)
