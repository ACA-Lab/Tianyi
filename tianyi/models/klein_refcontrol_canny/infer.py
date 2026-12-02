"""Edit an image using aligned Canny edges and the original RGB reference."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.flux2_klein.model import load_pipeline
from tianyi.models.image_to_image import run_cli


def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        reference = source.convert("RGB").resize((512, 512))
    gray = cv2.cvtColor(np.asarray(reference), cv2.COLOR_RGB2GRAY)
    edge = Image.fromarray(cv2.Canny(gray, 100, 200)).convert("RGB")
    request = {**request, "prompt": "refcontrol, " + request["prompt"]}
    sample_image(pipe, request, sampling, [edge, reference], generator_device="cpu")


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
