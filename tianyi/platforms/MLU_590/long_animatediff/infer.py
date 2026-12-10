"""Generate 32-frame LongAnimateDiff clips on MLU590."""

from pathlib import Path

import torch

from tianyi.models.animatediff_motion import load_single_file
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    torch.set_num_threads(8)
    set_precision()
    config = Path(__file__).resolve().parents[3] / "models/long_animatediff/config.json"
    run_cli(
        load_single_file,
        config,
        placement_override="resident",
        resident_device="mlu:0",
        generator_device="mlu:0",
    )
