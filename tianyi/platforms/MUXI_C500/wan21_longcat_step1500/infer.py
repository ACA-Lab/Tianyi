"""Generate videos with the Wan2.1 LongCat step-1500 LoRA on MetaX C500."""

from pathlib import Path

from tianyi.models.video_diffusion import run_cli, write_rounded_video
from tianyi.models.wan_longcat import load_pipeline

if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        save_video=write_rounded_video,
    )
