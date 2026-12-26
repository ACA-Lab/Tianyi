"""Generate images with FantasyMix on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/fantasy_mix/config.json"


def load_pipeline(config):
    for module in (
        "deepspeed",
        "xformers",
        "transformer_engine",
        "bitsandbytes",
        "apex",
    ):
        sys.modules[module] = None

    from diffusers import PNDMScheduler

    from tianyi.platforms.MLU_590.precision import set_precision
    from tianyi.platforms.MLU_590.stable_diffusion import load_pretrained

    set_precision()
    return load_pretrained(config, PNDMScheduler)


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
