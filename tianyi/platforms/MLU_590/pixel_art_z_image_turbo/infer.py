"""Generate images with Pixel Art Style LoRA for Z-Image-Turbo on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.z_image_lora import load_pipeline

if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3]
        / "models/pixel_art_z_image_turbo/config.json"
    )
    run_cli(partial(load_pipeline, adapter_name="pixel_art"), config, __doc__)
