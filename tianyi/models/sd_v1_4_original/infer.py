"""Generate images with Stable Diffusion v1.4 Original."""

from pathlib import Path

import numpy as np
import torch
from diffusers import KDPM2AncestralDiscreteScheduler
from pytorch_lightning.callbacks import ModelCheckpoint

from tianyi.models.stable_diffusion import load_single_file
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    # The original training checkpoint includes its monitoring callback and a NumPy float64 scalar.
    metadata_types = [
        ModelCheckpoint,
        np.core.multiarray.scalar,
        np.dtype,
        type(np.dtype("float64")),
    ]
    with torch.serialization.safe_globals(metadata_types):
        return load_single_file(config, scheduler_class=KDPM2AncestralDiscreteScheduler)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
