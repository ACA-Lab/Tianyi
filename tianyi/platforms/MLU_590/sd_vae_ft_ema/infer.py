"""Reconstruct an RGB image with the Stable Diffusion FT-EMA VAE on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.vae_reconstruction import load, main
from tianyi.models.vae_reconstruction import reconstruct as reconstruct_image
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/sd_vae_ft_ema/config.json"
reconstruct = partial(reconstruct_image, device="mlu:0")


def load_model():
    set_precision()
    return load(CONFIG, device="mlu:0")


if __name__ == "__main__":
    main(load_model, reconstruct)
