"""Run FLUX.2 Klein 9B on MLU590."""

from functools import partial
from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.flux2_klein.model import edit, load_pipeline
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.flux2_klein import use_cpu_positions
from tianyi.platforms.MLU_590.precision import set_precision


def load_model(config):
    set_precision()
    use_cpu_positions()
    return load_pipeline(config, offload_device="mlu:0")


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        load_model,
        partial(edit, generator_device="mlu:0"),
        models / "flux2_klein_9b_edit" / "config.json",
        __doc__,
    )
