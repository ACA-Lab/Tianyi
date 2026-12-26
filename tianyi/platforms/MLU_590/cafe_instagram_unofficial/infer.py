"""Run Cafe Instagram Unofficial on MLU590."""

from functools import partial
from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.models.text_to_image import run_cli

MODEL = Path(__file__).resolve().parents[3] / "models/cafe_instagram_unofficial"


if __name__ == "__main__":
    run_cli(
        partial(load_sd15_single_file, device="mlu:0", upcast_vae=False),
        MODEL / "config.json",
        __doc__,
    )
