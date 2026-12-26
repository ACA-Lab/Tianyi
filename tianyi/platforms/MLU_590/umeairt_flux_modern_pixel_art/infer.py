"""Generate images with the FLUX Modern Pixel Art LoRA on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/umeairt_flux_modern_pixel_art/config.json"
)


def load_pipeline(config):
    for module in ("apex", "deepspeed", "xformers", "transformer_engine", "flash_attn"):
        sys.modules[module] = None

    from tianyi.models.flux_lora_fp16 import load_pipeline as load_flux
    from tianyi.platforms.MLU_590.flux import configure
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    return configure(load_flux(config, device="mlu:0"))


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
