"""Generate a video with Helios-Distilled."""

from functools import partial
from pathlib import Path

import torch
from diffusers import HeliosPyramidPipeline

from tianyi.models.diffusers_video_checkpoint import load_pipeline
from tianyi.models.video_diffusion import run_cli, write_truncated_video


def seed_upsampling(row, sampling):
    # Helios draws noise for both upsampling stages on the device.
    torch.cuda.manual_seed_all(row["seed"])
    return {}


if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, pipeline_class=HeliosPyramidPipeline),
        Path(__file__).with_name("config.json"),
        save_video=write_truncated_video,
        request_inputs=seed_upsampling,
    )
