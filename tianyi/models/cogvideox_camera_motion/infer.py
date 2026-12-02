"""Generate video with CogVideoX1.5 Prompt Camera Motion."""

from functools import partial
from pathlib import Path

from diffusers import CogVideoXImageToVideoPipeline

from tianyi.models.diffusers_video_checkpoint import load_pipeline
from tianyi.models.video_diffusion import run_cli

if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, pipeline_class=CogVideoXImageToVideoPipeline),
        Path(__file__).with_name("config.json"),
        image_conditioned=True,
    )
