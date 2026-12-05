"""Run Benjamin Paine's SD 1.5 image-to-image pipeline on MLU590."""

from functools import partial
from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.diffusers_img2img import edit_resized
from tianyi.models.image_to_image import run_cli
from tianyi.models.sd15_img2img import load_pipeline
from tianyi.platforms.MLU_590.precision import set_precision


def load_model(config):
    set_precision()
    options = {**config.get("loader_options", {}), "use_safetensors": True}
    return load_pipeline({**config, "loader_options": options}, device="mlu:0")


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        load_model,
        partial(edit_resized, size=(768, 512), generator_device="mlu:0"),
        models / "benjamin_paine_sd15_img2img" / "config.json",
        __doc__,
    )
