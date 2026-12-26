"""Upscale an image with DeepFloyd IF-II-L-v1.0 on MLU590."""

from pathlib import Path

from tianyi.models.deepfloyd_if_sr import main
from tianyi.models.deepfloyd_if_sr import upscale as upscale
from tianyi.platforms.MLU_590.deepfloyd_if_sr import load

CONFIG = Path(__file__).resolve().parents[3] / "models/deepfloyd_if_ii_l_v1/config.json"


def load_model():
    return load(CONFIG)


if __name__ == "__main__":
    main(load_model)
