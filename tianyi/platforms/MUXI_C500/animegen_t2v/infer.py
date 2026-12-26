"""Generate AnimeGen clips on MetaX C500."""

from pathlib import Path

from tianyi.models.animegen_t2v.infer import load_pipeline
from tianyi.models.video_diffusion import run_cli, write_rounded_video

CONFIG = Path(__file__).resolve().parents[3] / "models/animegen_t2v/config.json"

if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, save_video=write_rounded_video)
