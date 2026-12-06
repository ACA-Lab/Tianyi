"""Generate images with the mrfakename Z-Image-Turbo checkpoint on MLU590."""

from functools import partial
from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.text_to_image import run_cli
from tianyi.models.z_image_checkpoint import load_pipeline
from tianyi.platforms.MLU_590.z_image_rope import install

if __name__ == "__main__":
    install()
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        partial(load_pipeline, offload_device="mlu"),
        models / "mrfakename_z_image_turbo" / "config.json",
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )
