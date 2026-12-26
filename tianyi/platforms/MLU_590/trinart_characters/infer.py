"""Generate images with TrinArt Characters 19.2M on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import load_with_centered_group_norm

CONFIG = Path(__file__).resolve().parents[3] / "models/trinart_characters/config.json"


if __name__ == "__main__":
    run_cli(load_with_centered_group_norm, CONFIG, __doc__)
