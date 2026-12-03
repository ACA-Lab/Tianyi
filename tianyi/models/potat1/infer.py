"""Generate video with Potat1."""

from functools import partial
from pathlib import Path

from diffusers import TextToVideoSDPipeline

from tianyi.models.diffusers_video_checkpoint import load_pipeline as load_checkpoint
from tianyi.models.video_diffusion import run_cli, write_rounded_video

load_pipeline = partial(load_checkpoint, pipeline_class=TextToVideoSDPipeline)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        save_video=write_rounded_video,
    )
