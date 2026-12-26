"""Generate images from pose maps with Thibaud's SDXL OpenPose ControlNet."""

from pathlib import Path

from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.sdxl_base import download_base
from tianyi.models.sdxl_controlnet import load_pipeline


def load_controlnet(config, device="cuda:0"):
    base = {"pretrained_model_name_or_path": download_base(), "local_files_only": True}
    return load_pipeline(
        {"base": base, "controlnet": config["controlnet"]}, device=device
    )


def generate(pipe, request, sampling):
    with Image.open(request["image"]) as condition:
        sample_image(
            pipe, request, sampling, condition.convert("RGB"), generator_device="cpu"
        )


if __name__ == "__main__":
    run_cli(load_controlnet, generate, Path(__file__).with_name("config.json"), __doc__)
