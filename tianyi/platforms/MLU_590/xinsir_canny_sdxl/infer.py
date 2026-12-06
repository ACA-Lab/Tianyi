"""Generate SDXL images from Canny maps with Xinsir ControlNet on MLU590."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.sdxl_controlnet import (
    generate_from_map,
    load_dpm_pipeline,
)

CONFIG = Path(__file__).resolve().parents[3] / "models/xinsir_canny_sdxl/config.json"

if __name__ == "__main__":
    run_cli(load_dpm_pipeline, generate_from_map, CONFIG, __doc__)
