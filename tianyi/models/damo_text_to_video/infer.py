"""Generate video with DAMO Text-to-Video 1.7B."""

from pathlib import Path

from tianyi.models.modelscope_t2v import load_pipeline
from tianyi.models.video_diffusion import run_cli, write_rounded_video

if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        save_video=write_rounded_video,
    )
