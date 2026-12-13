"""Generate images with Stable Diffusion 3.5 Large on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/stable_diffusion_3_5_large/config.json"
)


def load_pipeline(config):
    # Native T5LayerNorm restores FP16 after normalizing the residual in FP32.
    for module in ("apex.normalization", "deepspeed", "transformer_engine", "xformers"):
        sys.modules[module] = None

    from tianyi.models.stable_diffusion_3_5_large.infer import (
        load_pipeline as load_sd35,
    )

    set_precision()
    return load_sd35(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
