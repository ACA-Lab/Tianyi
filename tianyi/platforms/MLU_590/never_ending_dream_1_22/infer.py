"""Generate images with NeverEnding Dream on MLU590."""

from functools import partial
from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from tianyi.models.stable_diffusion import load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    torch.set_num_threads(8)
    run_cli(
        partial(load_pipeline, device="mlu:0", upcast_vae=True),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
