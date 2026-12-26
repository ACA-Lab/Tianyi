"""Generate images with SDXL StickerSheet on MLU590."""

from pathlib import Path

from tianyi.models.sdxl_sticker_sheet.infer import generate
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sdxl_base_lora import load_with_fp16_unet

CONFIG = Path(__file__).resolve().parents[3] / "models/sdxl_sticker_sheet/config.json"


if __name__ == "__main__":
    run_cli(load_with_fp16_unet, CONFIG, __doc__, generate=generate)
