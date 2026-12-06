"""Restore an RGB image with Swin2SR Lightweight 2× on MLU590."""

from pathlib import Path

from tianyi.models import swin2sr
from tianyi.models.swin2sr import upscale
from tianyi.platforms.MLU_590.precision import set_precision

__all__ = ["load_model", "upscale"]


def load_model():
    set_precision()
    config = Path(swin2sr.__file__).parent / "swin2sr_lightweight_x2" / "config.json"
    return swin2sr.load(config, device="mlu:0")


if __name__ == "__main__":
    swin2sr.main(load_model)
