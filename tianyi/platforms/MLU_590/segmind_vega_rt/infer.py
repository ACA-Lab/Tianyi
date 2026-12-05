"""Run Segmind VegaRT on MLU590."""

from functools import partial
from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.segmind_vega_rt.infer import load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        partial(load_pipeline, device="mlu:0", add_watermarker=False),
        models / "segmind_vega_rt" / "config.json",
        __doc__,
    )
