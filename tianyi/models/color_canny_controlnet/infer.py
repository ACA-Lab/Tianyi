"""Condition SD1.5 on an RGB reference with dark Canny edges."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.sd15_controlnet.coco import load_pipeline


def generate(pipe, request, sampling, *, generator_device="cuda:0"):
    size = (sampling["width"], sampling["height"])
    with Image.open(request["image"]) as source:
        rgb = np.array(source.convert("RGB").resize(size, Image.Resampling.LANCZOS))
    edges = cv2.Canny(rgb, 100, 200)
    rgb[edges > 0] = (25, 25, 25)
    sample_image(
        pipe, request, sampling, Image.fromarray(rgb), generator_device=generator_device
    )


if __name__ == "__main__":
    run_cli(load_pipeline, generate, Path(__file__).with_name("config.json"), __doc__)
