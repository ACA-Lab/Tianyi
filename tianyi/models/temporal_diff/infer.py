"""Generate 16-frame videos with the TemporalDiff motion adapter."""

from pathlib import Path

from diffusers.utils import export_to_video

from tianyi.models.animatediff_motion import load_single_file
from tianyi.models.video_diffusion import run_cli

if __name__ == "__main__":
    run_cli(
        load_single_file,
        Path(__file__).with_name("config.json"),
        save_video=export_to_video,
    )
