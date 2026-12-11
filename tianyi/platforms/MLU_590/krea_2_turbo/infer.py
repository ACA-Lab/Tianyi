"""Generate images with the original Krea 2 Turbo checkpoint on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.krea2_turbo_pipeline import load_pipeline

CONFIG = Path(__file__).resolve().parents[3] / "models/krea_2_turbo/config.json"

if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
