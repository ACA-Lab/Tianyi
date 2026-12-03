"""Reconstruct an RGB image with SDXL VAE FP16 Fix."""

from pathlib import Path

from tianyi.models.vae_reconstruction import load, main, reconstruct

__all__ = ["load_model", "reconstruct"]


def load_model():
    return load(Path(__file__).with_name("config.json"))


if __name__ == "__main__":
    main(load_model)
