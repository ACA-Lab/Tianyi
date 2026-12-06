"""Run Basil Mix on MLU590."""

from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.models.text_to_image import run_cli

MODEL = Path(__file__).resolve().parents[3] / "models/basil_mix"


def load_pipeline(config):
    checkpoint = {**config["checkpoint"], "filename": "basil mix.ckpt"}
    return load_sd15_single_file(
        {**config, "checkpoint": checkpoint}, device="mlu:0", upcast_vae=False
    )


if __name__ == "__main__":
    run_cli(load_pipeline, MODEL / "config.json", __doc__)
