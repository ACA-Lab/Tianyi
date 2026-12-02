"""Generate video with LTX-Video 0.9.5."""

from functools import partial
from pathlib import Path

from diffusers import LTXPipeline

from tianyi.models.diffusers_video_checkpoint import load_pipeline
from tianyi.models.video_diffusion import run_cli

if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, pipeline_class=LTXPipeline),
        Path(__file__).with_name("config.json"),
    )
