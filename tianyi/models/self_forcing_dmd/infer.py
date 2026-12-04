"""Generate a video with the native Self-Forcing DMD sampler."""

from pathlib import Path

from tianyi.models.wan_author_cli import run_cli

if __name__ == "__main__":
    run_cli(
        Path("/opt/tianyi/self-forcing"),
        Path(__file__).with_name("config.json"),
        __doc__,
        Path("/outputs/self-forcing.mp4"),
    )
