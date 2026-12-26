"""Upscale an image with RealWebPhoto DAT2 on MLU590."""

import json
from pathlib import Path

from tianyi.models.sr_cli import main
from tianyi.platforms.MLU_590.dat import load_dat, upscale

CONFIG = Path(__file__).with_name("config.json")


def load_model():
    return load_dat(json.loads(CONFIG.read_text())["checkpoint"])


if __name__ == "__main__":
    main(load_model, upscale, __doc__)
