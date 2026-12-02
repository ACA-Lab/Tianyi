"""Generate videos with a-r-r-o-w/cogvideox-disney-adamw-4000-0.0003-constant."""

from pathlib import Path

from tianyi.models.video_diffusion import load_cogvideox, run_cli

if __name__ == "__main__":
    run_cli(load_cogvideox, Path(__file__).with_name("config.json"))
