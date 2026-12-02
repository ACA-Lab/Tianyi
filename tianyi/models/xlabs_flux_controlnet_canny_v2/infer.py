"""Generate an image with XLabs FLUX ControlNet Canny v2."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.xlabs_controlnet.model import generate, load_pipeline

if __name__ == "__main__":
    run_cli(
        load_pipeline,
        generate,
        Path(__file__).with_name("config.json"),
        __doc__,
    )
