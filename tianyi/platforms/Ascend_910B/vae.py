"""Reconstruct an RGB image with a diffusion VAE on Ascend 910B."""

from functools import partial
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from tianyi.models.vae_reconstruction import load
from tianyi.models.vae_reconstruction import reconstruct as reconstruct_image

MODELS = Path(__file__).resolve().parents[2] / "models"
reconstruct = partial(reconstruct_image, device="npu:0")


def load_vae(name):
    torch.npu.set_device(0)
    torch.npu.conv.allow_hf32 = False
    torch.npu.matmul.allow_hf32 = False
    return load(MODELS / name / "config.json", device="npu:0")
