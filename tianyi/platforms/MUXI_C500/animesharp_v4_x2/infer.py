"""Upscale images with AnimeSharp V4 Fast on MetaX C500."""

from pathlib import Path

from tianyi.models import spandrel_sr
from tianyi.platforms.MUXI_C500.spandrel_sr import upscale


def load_model():
    config = Path(__file__).parents[3] / "models" / "animesharp_v4_x2" / "config.json"
    return spandrel_sr.load(config)


if __name__ == "__main__":
    spandrel_sr.main(load_model, upscale, __doc__)
