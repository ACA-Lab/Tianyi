"""Generate images with Realistic Skin Style on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import load_with_fp16_bias

CONFIG = Path(__file__).resolve().parents[3] / "models/realistic_skin_style/config.json"


if __name__ == "__main__":
    run_cli(load_with_fp16_bias, CONFIG, __doc__)
