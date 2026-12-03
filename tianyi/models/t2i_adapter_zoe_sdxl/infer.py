"""Generate an image from a relative depth map and a prompt."""

from pathlib import Path

from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.sdxl_base import download_base
from tianyi.models.sdxl_t2i_adapter import load_pipeline


def load_adapter(config):
    base = {"pretrained_model_name_or_path": download_base(), "local_files_only": True}
    return load_pipeline({"base": base, "adapter": config["adapter"]})


def generate(pipe, request, sampling):
    with Image.open(request["image"]) as depth:
        sample_image(pipe, request, sampling, depth.convert("RGB"))


if __name__ == "__main__":
    run_cli(load_adapter, generate, Path(__file__).with_name("config.json"), __doc__)
