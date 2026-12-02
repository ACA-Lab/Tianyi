"""Generate video with HunyuanVideo Diffusers."""

from pathlib import Path

from tianyi.models.hunyuan_video import load_hunyuanvideo
from tianyi.models.video_diffusion import run_cli

if __name__ == "__main__":
    run_cli(load_hunyuanvideo, Path(__file__).with_name("config.json"))
