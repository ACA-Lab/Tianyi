"""Generate images with the Knollingcase v4 embedding on MLU590."""

from functools import partial
from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.sd21_textual_inversion import load_pipeline
from tianyi.models.text_to_image import run_cli

MODEL = Path(__file__).resolve().parents[3] / "models/knollingcase_sd2_embedding"

if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, device="mlu:0", upcast_vae=True),
        MODEL / "config.json",
        __doc__,
    )
