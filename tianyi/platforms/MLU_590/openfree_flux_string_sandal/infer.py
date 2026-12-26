"""Generate an image with the FLUX String Sandal LoRA on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux_lora_bf16 import load_pipeline

MODEL = Path(__file__).resolve().parents[3] / "models/openfree_flux_string_sandal"


if __name__ == "__main__":
    run_cli(load_pipeline, MODEL / "config.json", __doc__)
