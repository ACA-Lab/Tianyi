"""Run HimawariMix v8 on MLU590."""

from functools import partial
from pathlib import Path

import torch_mlu  # noqa: F401
from diffusers import PNDMScheduler

from tianyi.models.stable_diffusion import load_embedded_single_file
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    load = partial(
        load_embedded_single_file,
        scheduler_class=PNDMScheduler,
        upcast_vae=False,
        device="mlu:0",
    )
    run_cli(load, models / "himawari_mix_v8" / "config.json", __doc__)
