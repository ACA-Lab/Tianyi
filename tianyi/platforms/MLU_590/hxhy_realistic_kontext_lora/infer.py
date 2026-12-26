"""Apply HXHY Realistic Kontext LoRA on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.kontext_dev import load_pipeline

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/hxhy_realistic_kontext_lora/config.json"
)


if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    from tianyi.models.hxhy_realistic_kontext_lora.infer import prepare_image
    from tianyi.models.kontext_dev.model import edit

    run_cli(
        load_pipeline,
        partial(edit, prepare_image=prepare_image, generator_device="mlu:0"),
        CONFIG,
        __doc__,
    )
