"""Generate images with SomethingV2 on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/something_v2/config.json"


def load_mlu_pipeline(config):
    for module in (
        "deepspeed",
        "xformers",
        "transformer_engine",
        "bitsandbytes",
        "apex",
    ):
        sys.modules[module] = None

    from diffusers import DDIMScheduler

    from tianyi.models.stable_diffusion import load_pipeline
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    scheduler = DDIMScheduler.from_config(config["scheduler"])
    return load_pipeline(config, device="mlu:0", scheduler=scheduler, upcast_vae=True)


if __name__ == "__main__":
    run_cli(load_mlu_pipeline, CONFIG, __doc__)
