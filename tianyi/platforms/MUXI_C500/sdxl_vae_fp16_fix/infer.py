"""Reconstruct an RGB image with SDXL VAE FP16 Fix on MetaX C500."""

from tianyi.models.sdxl_vae_fp16_fix.infer import load_model
from tianyi.models.vae_reconstruction import main

if __name__ == "__main__":
    main(load_model)
