"""Generate images with StudioGhibli.Redmond V2 on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sdxl_base_lora import load_with_fp16_unet

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/studio_ghibli_redmond_v2/config.json"
)


if __name__ == "__main__":
    run_cli(load_with_fp16_unet, CONFIG, __doc__)
