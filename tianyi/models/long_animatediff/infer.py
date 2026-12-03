"""Generate 32-frame clips with the LongAnimateDiff motion checkpoint."""

from pathlib import Path

from tianyi.models.animatediff_motion import load_single_file
from tianyi.models.video_diffusion import run_cli

if __name__ == "__main__":
    run_cli(load_single_file, Path(__file__).with_name("config.json"))
