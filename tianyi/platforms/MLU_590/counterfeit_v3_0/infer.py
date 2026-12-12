"""Generate images with Counterfeit V3.0 on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/counterfeit_v3_0/config.json"


def load_pipeline(config):
    for module in ("deepspeed", "xformers", "transformer_engine"):
        sys.modules[module] = None

    from diffusers import PNDMScheduler

    from tianyi.models.stable_diffusion import load_embedded_single_file
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    return load_embedded_single_file(
        config, scheduler_class=PNDMScheduler, upcast_vae=False, device="mlu:0"
    )


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
