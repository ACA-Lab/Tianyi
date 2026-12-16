"""Generate images with Kohaku XL Delta on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sdxl_precision import load_pipeline

CONFIG = Path(__file__).resolve().parents[3] / "models/kohaku_xl_delta/config.json"


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
