"""Generate images with the Shakker FilmPortrait LoRA on MLU590."""

from pathlib import Path

from tianyi.models.shakker_film_portrait_author.infer import generate
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux_lora_fused import load_pipeline

if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models/shakker_film_portrait_author"
    run_cli(load_pipeline, model / "config.json", __doc__, generate=generate)
