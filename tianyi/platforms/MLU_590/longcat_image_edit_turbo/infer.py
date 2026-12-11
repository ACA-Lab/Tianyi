"""Edit images with LongCat-Image-Edit-Turbo on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    for backend in ("transformer_engine", "xformers", "deepspeed"):
        sys.modules[backend] = None
    from tianyi.models.longcat_image_pipeline import edit, load_edit_pipeline

    set_precision()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/longcat_image_edit_turbo/config.json"
    )
    run_cli(partial(load_edit_pipeline, offload_device="mlu"), edit, config, __doc__)
