"""Outpaint a pinhole reference into a 360-degree equirectangular panorama."""

from pathlib import Path

from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.flux2_klein.model import load_pipeline as load_klein
from tianyi.models.image_to_image import run_cli
from tianyi.models.klein_360_erp_outpaint.projection import project_image


def load_pipeline(config):
    return load_klein(config), config["projection"], config["prompt_prefix"]


def edit(model, request, sampling):
    pipe, camera, prefix = model
    with Image.open(request["image"]) as source:
        control = project_image(
            source.convert("RGB"), camera, (sampling["width"], sampling["height"])
        )
    request = {**request, "prompt": f"{prefix}\n{request['prompt']}"}
    sample_image(pipe, request, sampling, control, generator_device="cpu")


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
