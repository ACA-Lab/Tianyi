"""Generate video with the eight-step AnimateDiff-Lightning adapter on MLU590."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.animatediff_lightning_8step.infer import load_pipeline
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    torch.set_num_threads(4)
    set_precision()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/animatediff_lightning_8step/config.json"
    )
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        config,
        resident_device="mlu:0",
        generator_device="mlu:0",
    )
