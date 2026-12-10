"""Generate videos with AnimateDiff Motion Adapter v1.5-2 on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from diffusers import DDIMScheduler

from tianyi.models.animatediff_motion import load_pipeline
from tianyi.models.animatediff_motion_v15_2 import infer as reference
from tianyi.models.ltxv_webp import encode_rgb_h264
from tianyi.models.video_diffusion import run_cli


def save_video(frames, output, fps):
    encode_rgb_h264(
        frames,
        frames[0].size,
        output,
        fps=fps,
        faststart=True,
        ffmpeg="/usr/bin/ffmpeg",
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    run_cli(
        partial(load_pipeline, scheduler_class=DDIMScheduler),
        Path(reference.__file__).with_name("config.json"),
        save_video,
    )
