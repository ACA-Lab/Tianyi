"""Generate images with Robo Diffusion 2 Base on MLU590."""

from functools import partial
from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.robo_diffusion_2_base.infer import load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    config = Path(__file__).resolve().parents[3] / "models/robo_diffusion_2_base"
    run_cli(partial(load_pipeline, device="mlu:0"), config / "config.json", __doc__)
