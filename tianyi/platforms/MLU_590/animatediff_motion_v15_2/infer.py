"""Generate 16 frames with AnimateDiff Motion Adapter v1.5-2 on MLU590."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

if __name__ == "__main__":
    prepare_runtime()
    torch.set_num_threads(4)

    from diffusers import DDIMScheduler

    from tianyi.models.animatediff_motion import load_pipeline

    config = (
        Path(__file__).resolve().parents[3]
        / "models/animatediff_motion_v15_2/config.json"
    )
    run_cli(
        partial(load_pipeline, scheduler_class=DDIMScheduler),
        config,
        offload_device="mlu:0",
    )
