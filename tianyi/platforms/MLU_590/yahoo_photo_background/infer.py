"""Generate a new background with Yahoo's inpainting pipeline on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers", "flash_attn"):
        sys.modules[backend] = None
    from tianyi.models.yahoo_photo_background import infer

    torch.set_num_threads(8)
    set_precision()
    run_cli(
        partial(infer.load_pipeline, device="mlu:0"),
        partial(infer.edit, generator_device="mlu:0"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
