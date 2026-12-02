"""Restore faded photographs with FLUX.1 Kontext."""

from functools import partial
from pathlib import Path

import torch
from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import edit as edit_kontext
from tianyi.models.kontext_dev.model import load_pipeline as load_kontext


def load_pipeline(config):
    torch.set_num_threads(4)
    return load_kontext(config)


def fade(image, size):
    grayscale = image.resize(size).convert("L").convert("RGB")
    return Image.blend(grayscale, Image.new("RGB", size, (219, 204, 179)), 0.35)


edit = partial(edit_kontext, prepare_image=fade)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
