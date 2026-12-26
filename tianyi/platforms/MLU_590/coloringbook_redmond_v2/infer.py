"""Generate images with ColoringBookRedmond V2 on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/coloringbook_redmond_v2/config.json"
)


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

    from tianyi.models.diffusion_lora import load_pipeline as load_sdxl_lora
    from tianyi.platforms.MLU_590.precision import set_precision

    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    set_precision()
    return load_sdxl_lora(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )
