"""Edit an image with the original Stable Diffusion XL base components."""

from functools import partial
from pathlib import Path

import torch
from diffusers import AutoPipelineForImage2Image

from tianyi.models.diffusers_img2img import edit_resized
from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, device="cuda:0"):
    weights = download_files(**config["checkpoint"])
    return AutoPipelineForImage2Image.from_pretrained(
        weights, torch_dtype=torch.float16, local_files_only=True
    ).to(device)


def main():
    run_cli(
        load_pipeline,
        partial(edit_resized, size=(1024, 1024)),
        Path(__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
