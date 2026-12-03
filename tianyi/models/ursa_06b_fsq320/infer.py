"""Generate video with URSA-0.6B-FSQ320."""

from pathlib import Path

from tianyi.models.ursa import load_ursa
from tianyi.models.video_diffusion import run_cli

if __name__ == "__main__":
    run_cli(load_ursa, Path(__file__).with_name("config.json"))
