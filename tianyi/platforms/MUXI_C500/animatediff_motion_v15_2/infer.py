"""Generate videos with AnimateDiff Motion Adapter v1.5-2 on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from diffusers import DDIMScheduler

from tianyi.models.animatediff_motion import load_pipeline
from tianyi.models.animatediff_motion_v15_2 import infer as reference
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MUXI_C500.animatediff_motion import save_video

if __name__ == "__main__":
    torch.set_num_threads(4)
    run_cli(
        partial(load_pipeline, scheduler_class=DDIMScheduler),
        Path(reference.__file__).with_name("config.json"),
        save_video,
    )
