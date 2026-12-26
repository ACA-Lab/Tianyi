"""Generate images with Vishu the Cat on MLU590."""

from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import load_pretrained

CONFIG = Path(__file__).resolve().parents[3] / "models/vishu_the_cat/config.json"


if __name__ == "__main__":
    torch.set_num_threads(4)
    run_cli(load_pretrained, CONFIG, __doc__)
