"""Animate a still image with VDO Stable Video Diffusion XT 1.1."""

from pathlib import Path

from tianyi.models.stable_video_diffusion import load_pipeline, resize_condition
from tianyi.models.video_diffusion import run_cli

if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        image_only=True,
        prepare_condition=resize_condition,
    )
