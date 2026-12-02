"""Generate video with AnimateDiff Motion Adapter v1.5-3."""

from functools import partial
from pathlib import Path

from diffusers import EulerAncestralDiscreteScheduler

from tianyi.models.animatediff_motion import load_pipeline
from tianyi.models.video_diffusion import run_cli

if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, scheduler_class=EulerAncestralDiscreteScheduler),
        Path(__file__).with_name("config.json"),
    )
