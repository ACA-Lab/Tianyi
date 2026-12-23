"""Generate an image with the FLUX Fashion Hut Modeling LoRA on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux_dev_lora import load_pipeline

if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models/prithiv_flux_fashion_hut"
    run_cli(load_pipeline, model / "config.json", __doc__)
