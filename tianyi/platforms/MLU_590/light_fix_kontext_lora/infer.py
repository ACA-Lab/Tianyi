"""Adjust a subject's lighting to match its background on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.kontext_dev import load_pipeline

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/light_fix_kontext_lora/config.json"
)


if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    from tianyi.models.kontext_dev.kohya import apply_kohya_lora
    from tianyi.models.kontext_dev.model import edit

    run_cli(
        partial(load_pipeline, attach=apply_kohya_lora),
        partial(edit, generator_device="mlu:0"),
        CONFIG,
        __doc__,
    )
