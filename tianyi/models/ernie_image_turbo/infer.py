"""Generate images with ERNIE Image Turbo."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.ernie_image_pipeline import load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(
        partial(load_pipeline, upcast_vae=True),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
