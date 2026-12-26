"""Generate images with the Studio Ghibli Style SDXL LoRA on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/kappaneuro_studio_ghibli_style/config.json"
)


def load_mlu_pipeline(config):
    for module in (
        "apex",
        "bitsandbytes",
        "deepspeed",
        "transformer_engine",
        "xformers",
    ):
        sys.modules[module] = None

    import torch

    from tianyi.models.diffusion_lora import load_lora_pipeline
    from tianyi.platforms.MLU_590.precision import set_precision

    torch.set_num_threads(4)
    set_precision()
    return load_lora_pipeline(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(load_mlu_pipeline, CONFIG, __doc__)
