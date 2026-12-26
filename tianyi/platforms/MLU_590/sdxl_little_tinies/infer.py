"""Generate images with SDXL Little Tinies on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/sdxl_little_tinies/config.json"


def load_pipeline(config):
    for module in (
        "deepspeed",
        "xformers",
        "transformer_engine",
        "bitsandbytes",
        "apex",
    ):
        sys.modules[module] = None

    import peft.tuners.lora.model as lora
    import torch_mlu  # noqa: F401

    from tianyi.models.sdxl_lora import load_pipeline as load_sdxl_lora

    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    return load_sdxl_lora(config, device="mlu:0", safety_checker=None)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )
