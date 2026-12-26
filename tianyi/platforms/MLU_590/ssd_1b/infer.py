"""Generate SSD-1B images on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/ssd_1b/config.json"


def load_pipeline(config):
    for package in ("deepspeed", "xformers", "transformer_engine"):
        sys.modules[package] = None

    from tianyi.models.ssd_1b.infer import load_pipeline as load_ssd_pipeline
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    return load_ssd_pipeline(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(
        load_pipeline, CONFIG, __doc__, sampling_overrides={"generator_device": "mlu:0"}
    )
