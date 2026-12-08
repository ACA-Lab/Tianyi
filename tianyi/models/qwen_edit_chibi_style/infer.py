"""Apply Qwen Edit 2509 Chibi Style to an RGB image."""

from pathlib import Path

from PIL import Image, ImageOps

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import load_single as load_pipeline


def edit(pipe, request, sampling, *, generator_device="cuda"):
    with Image.open(request["image"]) as source:
        image = ImageOps.fit(
            source.convert("RGB"), (512, 512), method=Image.Resampling.LANCZOS
        )
    request = {**request, "prompt": "3D Chibi Style " + request["prompt"]}
    sample_image(pipe, request, sampling, image, generator_device=generator_device)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
