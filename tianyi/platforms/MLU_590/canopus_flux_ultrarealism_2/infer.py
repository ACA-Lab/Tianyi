"""Generate an image with Canopus FLUX UltraRealism 2.0 on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux_lora_bf16 import load_pipeline

MODEL = Path(__file__).resolve().parents[3] / "models/canopus_flux_ultrarealism_2"


if __name__ == "__main__":
    run_cli(load_pipeline, MODEL / "config.json", __doc__)
