"""Run Replicant test01 on MLU590."""

import json
from pathlib import Path

import torch_mlu  # noqa: F401
from diffusers import PNDMScheduler

from tianyi.models.stable_diffusion import load_embedded_single_file
from tianyi.models.text_to_image import run_cli

MODELS = Path(__file__).resolve().parents[3] / "models"


def load_pipeline(config):
    # The archived runs use the same SD 2.1 base config as Replicant V2.0.
    base = json.loads((MODELS / "replicant_v2_0" / "config.json").read_text())
    return load_embedded_single_file(
        {**config, "pipeline_config": base["pipeline_config"]},
        scheduler_class=PNDMScheduler,
        device="mlu:0",
    )


if __name__ == "__main__":
    run_cli(load_pipeline, MODELS / "replicant_test01" / "config.json", __doc__)
