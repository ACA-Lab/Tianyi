"""Swin2SR Realworld 4× BSRGAN-PSNR inference."""

from pathlib import Path

from tianyi.models.swin2sr import load, main, upscale

__all__ = ["load_model", "upscale"]


def load_model():
    return load(Path(__file__).with_name("config.json"))


if __name__ == "__main__":
    main(load_model)
