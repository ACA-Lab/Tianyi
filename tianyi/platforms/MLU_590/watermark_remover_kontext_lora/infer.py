"""Apply the Watermark Remover LoRA to a FLUX.1 Kontext image on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.kontext_dev import load_pipeline

if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    from tianyi.models.watermark_remover_kontext_lora import infer

    run_cli(
        partial(load_pipeline, load_lora_first=True),
        infer.edit_at_source_size,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
