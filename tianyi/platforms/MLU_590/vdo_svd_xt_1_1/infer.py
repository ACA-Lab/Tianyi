"""Animate a still image with VDO Stable Video Diffusion XT 1.1 on MLU590."""

from pathlib import Path

import torch

from tianyi.models.stable_video_diffusion import load_pipeline, resize_condition
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    torch.set_num_threads(8)
    set_precision()
    config = Path(__file__).resolve().parents[3] / "models/vdo_svd_xt_1_1/config.json"
    run_cli(
        load_pipeline,
        config,
        image_only=True,
        prepare_condition=resize_condition,
        placement_override="resident",
        resident_device="mlu:0",
    )
