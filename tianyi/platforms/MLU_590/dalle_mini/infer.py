"""Generate 256 × 256 images with DALL·E Mini on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.dalle_mega.infer import generate_image, load_pipeline

if __name__ == "__main__":
    config = Path(__file__).resolve().parents[3] / "models/dalle_mini/config.json"
    load = partial(load_pipeline, use_checkpoint_defaults=False)
    run_cli(load, config, __doc__, generate=generate_image)
