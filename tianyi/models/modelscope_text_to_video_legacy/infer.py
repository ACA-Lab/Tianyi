"""Generate video with ModelScope Text-to-Video 1.7B Legacy."""

from pathlib import Path

from tianyi.models.modelscope_t2v import load_pipeline
from tianyi.models.video_diffusion import run_cli, write_truncated_video

if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        save_video=write_truncated_video,
    )
