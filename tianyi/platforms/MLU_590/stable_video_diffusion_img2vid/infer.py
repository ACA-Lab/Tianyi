"""Animate a still image with Stable Video Diffusion on MLU590."""

from pathlib import Path

import torch

from tianyi.models.stable_video_diffusion import load_pipeline
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    torch.set_num_threads(8)
    set_precision()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/stable_video_diffusion_img2vid/config.json"
    )
    run_cli(
        load_pipeline,
        config,
        image_only=True,
        placement_override="resident",
        resident_device="mlu:0",
    )
