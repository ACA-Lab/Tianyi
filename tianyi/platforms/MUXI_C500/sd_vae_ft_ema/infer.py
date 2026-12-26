"""Reconstruct RGB images with the SD VAE FT-EMA on MetaX C500."""

from tianyi.models.sd_vae_ft_ema.infer import load_model
from tianyi.models.vae_reconstruction import main

if __name__ == "__main__":
    main(load_model)
