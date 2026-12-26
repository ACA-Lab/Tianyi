"""Edit an image with Step1X-Edit-v1p2-preview on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.step1x_v1p2 import edit, load_pipeline
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    config = Path("tianyi/models/step1x_edit_v1p2_preview/config.json")
    set_precision()
    run_cli(partial(load_pipeline, device="mlu"), edit, config, __doc__)
