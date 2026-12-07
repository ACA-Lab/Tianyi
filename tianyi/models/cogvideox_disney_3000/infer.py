"""Generate videos with a-r-r-o-w/cogvideox-disney-adamw-3000-0.0003."""

from pathlib import Path

from diffusers.utils import export_to_video

from tianyi.models.video_diffusion import load_cogvideox, run_cli

if __name__ == "__main__":
    run_cli(load_cogvideox, Path(__file__).with_name("config.json"), export_to_video)
