"""Generate video from text with the Wan2.2 TI2V 5B checkpoint."""

from pathlib import Path

from tianyi.models.video_diffusion import run_cli, write_rounded_video
from tianyi.models.wan_text_to_video import load_pipeline

if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        save_video=write_rounded_video,
    )
