"""Generate video with AnimateDiff Motion Adapter v1.4 on MLU590."""

from functools import partial
from pathlib import Path

import torch
from diffusers import DDIMScheduler

from tianyi.models.animatediff_motion import load_pipeline
from tianyi.models.animatediff_motion_v14.infer import write_gif_timeline
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    torch.set_num_threads(8)
    set_precision()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/animatediff_motion_v14/config.json"
    )
    run_cli(
        partial(load_pipeline, scheduler_class=DDIMScheduler),
        config,
        save_video=write_gif_timeline,
        placement_override="resident",
        resident_device="mlu:0",
    )
