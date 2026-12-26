"""Reconstruct a 40,000-splat avatar with the native LHM-1B checkpoint."""

import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch_mlu  # noqa: F401

from tianyi.models.lhm import checkpoint, reconstruct, run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/lhm_1b/config.json"


def reconstruct_mlu(config, image, output, source, seed):
    image, output, source = image.resolve(), output.resolve(), source.resolve()
    priors = source / "pretrained_models"
    for name in (
        "human_model_files/smplx/SMPLX_NEUTRAL.npz",
        "dense_sample_points/1_20000.ply",
    ):
        if not (priors / name).is_file():
            raise FileNotFoundError(priors / name)

    weights = checkpoint(config)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.mlu.set_device(0)
    torch.mlu.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.cnnl.allow_tf32 = True
    torch.backends.mlu.custom.allow_tf32 = False

    os.chdir(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        reconstruct(config, image, Path(directory), weights, device="mlu:0").replace(
            output
        )


if __name__ == "__main__":
    run_cli(CONFIG, reconstruct_mlu)
