"""Upscale an RGB image with AnimeSharp ESRGAN on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models import spandrel_sr
from tianyi.platforms.MLU_590.precision import set_precision

upscale = partial(spandrel_sr.upscale, device="mlu:0")


def load_model():
    set_precision()
    config = Path(spandrel_sr.__file__).parent / "animesharp_x4" / "config.json"
    return spandrel_sr.load(config, device="mlu:0")


if __name__ == "__main__":
    spandrel_sr.main(load_model, upscale)
