"""Generate images with Anything v3.0 (Linaqruf) on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import generate_from_noise

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/linaqruf_anything_v3_0/config.json"
)


if __name__ == "__main__":
    for name in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[name] = None

    from diffusers import PNDMScheduler

    from tianyi.models.stable_diffusion import load_single_file
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    run_cli(
        partial(load_single_file, device="mlu:0", scheduler_class=PNDMScheduler),
        CONFIG,
        __doc__,
        generate=generate_from_noise,
        sampling_overrides={"generator_device": "mlu:0"},
    )
