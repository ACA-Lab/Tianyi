"""Generate videos with AnimateDiff Motion Adapter v1.5 on MLU590."""

from pathlib import Path

import torch

from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    from diffusers import EulerAncestralDiscreteScheduler

    from tianyi.models.animatediff_motion import load_pipeline as load_motion_pipeline

    return load_motion_pipeline(config, scheduler_class=EulerAncestralDiscreteScheduler)


if __name__ == "__main__":
    torch.set_num_threads(4)
    set_precision()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/animatediff_motion_v15/config.json"
    )
    run_cli(load_pipeline, config, offload_device="mlu:0")
