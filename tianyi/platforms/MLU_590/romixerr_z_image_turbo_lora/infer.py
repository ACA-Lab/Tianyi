"""Generate images with the RomixERR Z-Image-Turbo LoRA on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.z_image_lora import load_pipeline

if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3]
        / "models/romixerr_z_image_turbo_lora/config.json"
    )
    run_cli(
        partial(load_pipeline, adapter_name="pixel_art", low_cpu_mem_usage=True),
        config,
        __doc__,
    )
