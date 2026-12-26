"""Generate images with Pixel Art XL and the SDXL 0.9 VAE on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/pixel_art_xl_vae09/config.json"


def main():
    for module in ("deepspeed", "xformers", "transformer_engine", "mistral_common"):
        sys.modules[module] = None

    from tianyi.models.sdxl_lora import load_pipeline
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    run_cli(
        partial(load_pipeline, device="mlu:0", add_watermarker=False), CONFIG, __doc__
    )


if __name__ == "__main__":
    main()
