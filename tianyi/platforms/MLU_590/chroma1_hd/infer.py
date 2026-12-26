"""Generate images with Chroma1 HD on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.chroma import load_pipeline

if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models/chroma1_hd"
    run_cli(load_pipeline, model / "config.json", __doc__)
