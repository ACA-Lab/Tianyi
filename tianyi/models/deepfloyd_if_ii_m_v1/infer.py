"""Upscale an image with DeepFloyd IF-II-M-v1.0."""

from pathlib import Path

from tianyi.models.deepfloyd_if_sr import load, main
from tianyi.models.deepfloyd_if_sr import upscale as upscale


def load_model():
    return load(Path(__file__).with_name("config.json"))


if __name__ == "__main__":
    main(load_model)
