"""Generate SD1.5 images with the original MSE VAE on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.sd_vae_ft_mse_original.infer", run_name="__main__")
