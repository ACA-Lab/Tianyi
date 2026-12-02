"""Generate image-conditioned videos with Wan2.1 I2V 14B 480P Diffusers."""

from pathlib import Path

from tianyi.models.wan_image_to_video import run_cli

if __name__ == "__main__":
    run_cli(Path(__file__).with_name("config.json"), __doc__)
