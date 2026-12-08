"""Reconstruct an RGB image with SDXL VAE on MetaX C500."""

from tianyi.models.sdxl_vae.infer import load_model
from tianyi.models.vae_reconstruction import main

if __name__ == "__main__":
    main(load_model)
