"""Generate images with the Shakker FLUX Vector Journey LoRA on MLU590."""

from pathlib import Path

from tianyi.models.shakker_flux_vector_journey.infer import generate
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux_lora_fused import load_pipeline

if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models/shakker_flux_vector_journey"
    run_cli(load_pipeline, model / "config.json", __doc__, generate=generate)
