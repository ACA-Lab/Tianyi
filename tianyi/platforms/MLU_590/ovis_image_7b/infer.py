"""Generate images with Ovis-Image-7B on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/ovis_image_7b/config.json"


def load_pipeline(config):
    for module in (
        "deepspeed",
        "xformers",
        "apex",
        "transformer_engine",
        "bitsandbytes",
    ):
        sys.modules[module] = None

    from tianyi.models.ovis_image_7b.infer import load_pipeline as load_checkpoint
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    return load_checkpoint(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
