"""Animate a reference image with Wan2.1 I2V 14B 720P on C500."""

from pathlib import Path

from tianyi.models.wan_image_to_video import run_cli

if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3] / "models/wan21_i2v_14b_720p/config.json"
    )
    run_cli(config, __doc__)
