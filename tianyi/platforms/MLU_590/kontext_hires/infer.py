"""Edit a reference image with Kontext HiRes on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import edit
from tianyi.platforms.MLU_590.kontext_dev import load_pipeline

CONFIG = Path(__file__).resolve().parents[3] / "models/kontext_hires/config.json"


if __name__ == "__main__":
    run_cli(load_pipeline, partial(edit, generator_device="mlu:0"), CONFIG, __doc__)
