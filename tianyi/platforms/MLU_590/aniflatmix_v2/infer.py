"""Generate images with AniFlatMix v2 on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/aniflatmix_v2/config.json"


def main():
    for module in ("deepspeed", "xformers", "transformer_engine"):
        sys.modules[module] = None

    from diffusers import PNDMScheduler

    from tianyi.models.stable_diffusion import load_single_file
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    run_cli(
        partial(load_single_file, device="mlu:0", scheduler_class=PNDMScheduler),
        CONFIG,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )


if __name__ == "__main__":
    main()
