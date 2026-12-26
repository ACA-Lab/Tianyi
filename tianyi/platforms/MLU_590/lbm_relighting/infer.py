"""Relight a foreground object using the background of its composite image."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.models.lbm_relighting import infer
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    run_cli(
        partial(infer.load_pipeline, device="mlu:0"),
        partial(infer.relight, seed_device=torch.mlu.manual_seed_all),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        prompt_required=False,
    )
