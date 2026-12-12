"""Generate images with ERNIE-Image on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/ernie_image/config.json"


def main():
    for module in ("deepspeed", "xformers", "apex"):
        sys.modules[module] = None

    from diffusers import utils
    from diffusers.utils import import_utils

    # This checkpoint has no LoRA. Skip PEFT's CUDA Transformer Engine imports.
    import_utils._peft_available = False
    utils.USE_PEFT_BACKEND = False

    from tianyi.models.ernie_image_pipeline import load_pipeline

    set_precision()
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        CONFIG,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )


if __name__ == "__main__":
    main()
