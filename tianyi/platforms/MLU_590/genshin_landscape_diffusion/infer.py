"""Generate images with Genshin Landscape Diffusion on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import load_pretrained

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/genshin_landscape_diffusion/config.json"
)


if __name__ == "__main__":
    run_cli(load_pretrained, CONFIG, __doc__)
