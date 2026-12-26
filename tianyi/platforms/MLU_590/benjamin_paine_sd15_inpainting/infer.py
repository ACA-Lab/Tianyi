"""Edit a full-frame mask with SD 1.5 Inpainting on MLU590."""

from functools import partial
from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from tianyi.models.benjamin_paine_sd15_inpainting.infer import load_pipeline
from tianyi.models.full_frame_inpainting import edit_full_frame
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def load_model(config):
    torch.set_num_threads(4)
    set_precision()
    return load_pipeline(config, device="mlu:0")


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        load_model,
        partial(edit_full_frame, size=512, generator_device="mlu:0"),
        models / "benjamin_paine_sd15_inpainting" / "config.json",
        __doc__,
    )
