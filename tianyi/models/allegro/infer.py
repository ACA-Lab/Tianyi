"""Generate 720p video with Allegro."""

from pathlib import Path

from tianyi.models.allegro_video import load_pipeline
from tianyi.models.video_diffusion import run_cli

if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"))
