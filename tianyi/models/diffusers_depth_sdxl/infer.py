"""Generate an image from a MiDaS depth map and caption using Diffusers Depth ControlNet SDXL."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.sdxl_controlnet import generate_from_map, load_dpm_pipeline

if __name__ == "__main__":
    run_cli(
        load_dpm_pipeline,
        generate_from_map,
        Path(__file__).with_name("config.json"),
        __doc__,
    )
