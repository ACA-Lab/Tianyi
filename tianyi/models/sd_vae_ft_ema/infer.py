"""Reconstruct an RGB image with Stability AI’s FT-EMA VAE."""

from pathlib import Path

import torch

from tianyi.models.vae_reconstruction import load, main, reconstruct

__all__ = ["load_model", "reconstruct"]


def load_model():
    torch.backends.cuda.matmul.allow_tf32 = False
    return load(Path(__file__).with_name("config.json"))


if __name__ == "__main__":
    main(load_model)
