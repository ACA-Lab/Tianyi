"""Edit an image with SD-Turbo on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    from tianyi.models.diffusers_img2img import edit_resized, load_pipeline

    set_precision()
    config = Path(__file__).resolve().parents[3] / "models/sd_turbo_img2img/config.json"
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        partial(edit_resized, size=(512, 512), generator_device="mlu:0"),
        config,
        __doc__,
    )
