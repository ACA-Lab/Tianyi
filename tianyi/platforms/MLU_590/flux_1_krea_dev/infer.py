"""Generate images with FLUX.1 Krea Dev on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux_model_offload import load_pipeline

CONFIG = Path(__file__).resolve().parents[3] / "models/flux_1_krea_dev/config.json"


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
