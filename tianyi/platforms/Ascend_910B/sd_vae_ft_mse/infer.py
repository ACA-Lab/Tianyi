"""Reconstruct an RGB image with the FT-MSE VAE on Ascend 910B."""

from functools import partial
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from tianyi.models.vae_reconstruction import load, main
from tianyi.models.vae_reconstruction import reconstruct as reconstruct_image

CONFIG = Path(__file__).resolve().parents[3] / "models/sd_vae_ft_mse/config.json"
reconstruct = partial(reconstruct_image, device="npu:0")


def load_model():
    torch.npu.set_device(0)
    torch.npu.conv.allow_hf32 = False
    torch.npu.matmul.allow_hf32 = False
    return load(CONFIG, device="npu:0")


if __name__ == "__main__":
    main(load_model, reconstruct)
