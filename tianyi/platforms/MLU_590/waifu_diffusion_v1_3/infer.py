"""Generate images with Waifu Diffusion v1.3 on MLU590."""

import codecs
import sys
from pathlib import Path

import numpy as np
import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/waifu_diffusion_v1_3/config.json"


def load_pipeline(config):
    for module in (
        "deepspeed",
        "xformers",
        "transformer_engine",
        "bitsandbytes",
        "apex",
    ):
        sys.modules[module] = None

    from diffusers import PNDMScheduler

    from tianyi.models.stable_diffusion import load_single_file

    set_precision()
    # The Lightning checkpoint stores NumPy scalar metadata.
    metadata = [
        (np.core.multiarray.scalar, "numpy.core.multiarray.scalar"),
        np.dtype,
        type(np.dtype("float64")),
        codecs.encode,
    ]
    with torch.serialization.safe_globals(metadata):
        return load_single_file(config, device="mlu:0", scheduler_class=PNDMScheduler)


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
