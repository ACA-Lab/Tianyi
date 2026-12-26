"""Generate Sketchstyle images on MLU590."""

from pathlib import Path

import torch
from diffusers import EulerAncestralDiscreteScheduler

from tianyi.models.stable_diffusion import load_pipeline
from tianyi.models.text_to_image import run_cli

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/sketchstyle_cutesexyrobutts/config.json"
)


def load_mlu_pipeline(config):
    pipe = load_pipeline(config, device="mlu:0")
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    return pipe


if __name__ == "__main__":
    torch.set_num_threads(4)
    run_cli(
        load_mlu_pipeline,
        CONFIG,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )
