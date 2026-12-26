"""Apply Ghibli Kontext LoRA on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.kontext_dev import load_pipeline

CONFIG = Path(__file__).resolve().parents[3] / "models/ghibli_kontext_lora/config.json"


if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    from tianyi.models.ghibli_kontext_lora.infer import resize_image
    from tianyi.models.kontext_dev.model import edit

    run_cli(
        partial(load_pipeline, load_lora_first=True),
        partial(edit, prepare_image=resize_image, generator_device="cpu"),
        CONFIG,
        __doc__,
    )
