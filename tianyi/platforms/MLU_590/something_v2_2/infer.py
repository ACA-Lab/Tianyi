"""Run SomethingV2.2 on MLU590."""

from pathlib import Path

import torch_mlu  # noqa: F401
from diffusers import PNDMScheduler

from tianyi.models.stable_diffusion import load_pipeline as load_stable_diffusion
from tianyi.models.text_to_image import run_cli

MODEL = Path(__file__).resolve().parents[3] / "models/something_v2_2"


def load_pipeline(config):
    scheduler = PNDMScheduler.from_pretrained(
        **config["checkpoint"], subfolder="scheduler"
    )
    return load_stable_diffusion(config, device="mlu:0", scheduler=scheduler)


if __name__ == "__main__":
    run_cli(load_pipeline, MODEL / "config.json", __doc__)
