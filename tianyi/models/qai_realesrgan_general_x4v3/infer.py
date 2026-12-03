"""Upscale a 128 × 128 RGB patch with Qualcomm's Real-ESRGAN General x4v3 export."""

from pathlib import Path

from tianyi.models.qai_realesrgan import load
from tianyi.models.qai_realesrgan import upscale as upscale
from tianyi.models.sr_cli import main


def load_model():
    return load(Path(__file__).with_name("config.json"))


if __name__ == "__main__":
    main(load_model, upscale, __doc__)
