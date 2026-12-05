"""Run SDXL-Turbo image-to-image on MLU590."""

from functools import partial
from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.diffusers_img2img import edit_resized, load_pipeline
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def load_model(config):
    set_precision()
    return load_pipeline(config, device="mlu:0")


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        load_model,
        partial(edit_resized, size=(512, 512), generator_device="mlu:0"),
        models / "sdxl_turbo_img2img" / "config.json",
        __doc__,
    )
