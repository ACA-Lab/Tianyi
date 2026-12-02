"""Generate video with THUDM CogVideoX-2B."""

from functools import partial
from pathlib import Path

from diffusers import CogVideoXPipeline
from diffusers.utils import export_to_video

from tianyi.models.cogvideo_checkpoint import load_pipeline
from tianyi.models.video_diffusion import run_cli

if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, pipeline_class=CogVideoXPipeline),
        Path(__file__).with_name("config.json"),
        save_video=export_to_video,
    )
