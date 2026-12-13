"""Generate stylized illustrations with Lumatales-FL on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux_lora_fused import load_pipeline

if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).resolve().parents[3]
        / "models"
        / "shakker_lumatales_author"
        / "config.json",
        __doc__,
    )
