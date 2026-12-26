"""Generate video with Animov 512x."""

from pathlib import Path

import torch
from diffusers import TextToVideoSDPipeline

from tianyi.models.diffusers_video_checkpoint import load_pipeline as load_checkpoint
from tianyi.models.video_diffusion import run_cli, write_rounded_video


def load_pipeline(config):
    torch.set_num_threads(4)
    return load_checkpoint(config, pipeline_class=TextToVideoSDPipeline)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        save_video=write_rounded_video,
    )
