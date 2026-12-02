"""Generate video with Zai CogVideoX-5B I2V."""

from functools import partial
from pathlib import Path

from diffusers import CogVideoXImageToVideoPipeline

from tianyi.models.cogvideo_checkpoint import load_pipeline
from tianyi.models.video_diffusion import run_cli

if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, pipeline_class=CogVideoXImageToVideoPipeline),
        Path(__file__).with_name("config.json"),
        image_conditioned=True,
    )
