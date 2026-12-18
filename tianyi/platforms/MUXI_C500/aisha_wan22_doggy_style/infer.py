"""Animate a reference image with the Aisha Wan 2.2 Doggy Style adapter."""

from pathlib import Path

from tianyi.models.video_diffusion import run_cli, write_rounded_video
from tianyi.models.wan22_dual_lora import load_pipeline

if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).resolve().parents[3]
        / "models/aisha_wan22_doggy_style/config.json",
        save_video=write_rounded_video,
        image_conditioned=True,
    )
