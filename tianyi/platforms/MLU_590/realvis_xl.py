"""Run the original FP32 RealVisXL single-file checkpoints on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli


def run(model, description):
    for module in ("transformer_engine", "xformers", "mistral_common", "deepspeed"):
        sys.modules[module] = None

    import torch_mlu  # noqa: F401

    from tianyi.models.stable_diffusion_xl import load_pipeline

    config = Path(__file__).resolve().parents[2] / "models" / model / "config.json"
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        config,
        description,
        sampling_overrides={"generator_device": "mlu:0"},
    )
