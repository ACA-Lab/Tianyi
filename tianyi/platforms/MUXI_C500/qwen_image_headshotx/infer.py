"""Generate a portrait with Qwen-Image HeadshotX on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.qwen_image_lora import load_pipeline as load_qwen_pipeline
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    return load_qwen_pipeline(config)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
