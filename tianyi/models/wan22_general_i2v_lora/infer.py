"""Animate a reference image with the Wan 2.2 General I2V adapters."""

from pathlib import Path

from tianyi.models.wan_distilled_lightx2v import generate

if __name__ == "__main__":
    generate(Path(__file__).with_name("config.json"))
