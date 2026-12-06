"""Generate a portrait with Qwen-Image HeadshotX on MLU590."""

from pathlib import Path

import torch

from tianyi.models.qwen_image_lora import build_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/qwen_image_headshotx/config.json"


def load_pipeline(config):
    torch.set_num_threads(4)
    set_precision()
    return build_pipeline(config).to("mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
