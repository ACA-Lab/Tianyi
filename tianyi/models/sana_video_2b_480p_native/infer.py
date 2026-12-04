"""Generate videos with the native SANA-Video 2B 480p release."""

from pathlib import Path

from tianyi.models.sana_video_native import run_cli

if __name__ == "__main__":
    run_cli(Path(__file__).with_name("config.json"), __doc__)
