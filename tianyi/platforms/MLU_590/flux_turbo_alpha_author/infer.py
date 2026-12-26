"""Generate images with the FLUX.1 Turbo Alpha LoRA on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux_lora_fused import load_pipeline

if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models/flux_turbo_alpha_author"
    run_cli(load_pipeline, model / "config.json", __doc__)
