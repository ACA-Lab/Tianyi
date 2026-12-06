"""Run IKEA Instructions XL on MLU590."""

from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.stable_diffusion_xl import load_lora_pipeline
from tianyi.models.text_to_image import run_cli

MODEL = Path(__file__).resolve().parents[3] / "models/ikea_instructions_xl"


def load_pipeline(config):
    checkpoint = {
        **config["checkpoint"],
        "revision": "462165984030d82259a11f4367a4eed129e94a7b",
    }
    return load_lora_pipeline({**config, "checkpoint": checkpoint}, device="mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, MODEL / "config.json", __doc__)
