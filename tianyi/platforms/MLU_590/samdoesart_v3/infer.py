"""Generate images with SamDoesArt v3 on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/samdoesart_v3/config.json"


def load_pipeline(config):
    for module in ("deepspeed", "xformers", "transformer_engine"):
        sys.modules[module] = None

    from diffusers import DDIMScheduler

    from tianyi.models.stable_diffusion import load_pipeline as load_sd
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    scheduler = DDIMScheduler.from_config(config["scheduler"])
    return load_sd(config, device="mlu:0", scheduler=scheduler)


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
