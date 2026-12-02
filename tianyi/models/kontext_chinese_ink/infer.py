"""Edit an RGB source with the Chinese Ink adapter from Kontext Style LoRAs."""

from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import edit
from tianyi.models.kontext_dev.model import load_pipeline as load_kontext


def load_pipeline(config):
    torch.set_num_threads(4)
    return load_kontext(config)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
