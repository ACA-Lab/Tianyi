"""Generate video with the AnimateLCM motion adapter and LCM LoRA."""

from functools import partial
from pathlib import Path

from diffusers import LCMScheduler

from tianyi.models.animatediff_motion import load_pipeline
from tianyi.models.video_diffusion import run_cli

if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, scheduler_class=LCMScheduler),
        Path(__file__).with_name("config.json"),
    )
