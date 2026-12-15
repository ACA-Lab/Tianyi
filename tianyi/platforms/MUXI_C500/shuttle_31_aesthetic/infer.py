"""Generate images with Shuttle 3.1 Aesthetic on MetaX C500."""

from pathlib import Path

from tianyi.models.shuttle_31_aesthetic.infer import load_pipeline
from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/shuttle_31_aesthetic/config.json"


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
