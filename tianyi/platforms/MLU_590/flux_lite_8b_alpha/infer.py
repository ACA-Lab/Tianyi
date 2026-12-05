"""Run FLUX.1 Lite 8B Alpha on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux import load_checkpoint

if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(load_checkpoint, models / "flux_lite_8b_alpha" / "config.json", __doc__)
