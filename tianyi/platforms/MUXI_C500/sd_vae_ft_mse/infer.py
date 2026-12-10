"""Reconstruct an RGB image with Stability AI's FT-MSE VAE on MetaX C500."""

from tianyi.models.sd_vae_ft_mse.infer import load_model
from tianyi.models.vae_reconstruction import main

if __name__ == "__main__":
    main(load_model)
