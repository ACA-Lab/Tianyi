"""Generate video with AnimateDiff Motion LoRA Tilt Down."""

from functools import partial
from pathlib import Path

from diffusers import DDIMScheduler

from tianyi.models.animatediff_motion import load_pipeline
from tianyi.models.video_diffusion import run_cli

if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, scheduler_class=DDIMScheduler),
        Path(__file__).with_name("config.json"),
    )
