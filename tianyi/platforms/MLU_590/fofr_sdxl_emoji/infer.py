"""Generate images with the fofr SDXL Emoji LoRA on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.svenn_sdxl_emoji.infer import load_mlu_pipeline

if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(load_mlu_pipeline, models / "fofr_sdxl_emoji/config.json", __doc__)
