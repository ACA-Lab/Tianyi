"""Generate images with LongCat-Image on MLU590."""

from functools import partial
from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.longcat_image_pipeline import load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        models / "longcat_image/config.json",
        __doc__,
        sampling_overrides={
            "width": 1024,
            "height": 1024,
            "enable_prompt_rewrite": True,
        },
    )
