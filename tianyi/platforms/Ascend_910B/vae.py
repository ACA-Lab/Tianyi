"""Reconstruct an RGB image with a diffusion VAE on Ascend 910B."""

from functools import partial
from pathlib import Path

from tianyi.models.vae_reconstruction import load
from tianyi.models.vae_reconstruction import reconstruct as reconstruct_image
from tianyi.platforms.Ascend_910B.device import use_fp32

MODELS = Path(__file__).resolve().parents[2] / "models"
reconstruct = partial(reconstruct_image, device="npu:0")


def load_vae(name):
    use_fp32()
    return load(MODELS / name / "config.json", device="npu:0")
