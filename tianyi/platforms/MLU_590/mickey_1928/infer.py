"""Generate images with Mickey 1928 on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590 import sdxl_base_lora

CONFIG = Path(__file__).resolve().parents[3] / "models/mickey_1928/config.json"


def load_pipeline(config):
    pipe = sdxl_base_lora.load_pipeline(config)
    return sdxl_base_lora.apply_fp16_unet(pipe, native_norm=True)


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
