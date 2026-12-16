"""Generate anime illustrations with the FLUX Anime Style Large LoRA."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/flux_anime_style_large/config.json"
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
    import torch

    from tianyi.models.diffusion_lora import load_lora_pipeline
    from tianyi.platforms.MLU_590.precision import set_precision

    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    torch.set_num_threads(4)
    set_precision()
    return load_lora_pipeline(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )
