"""Reconstruct RGB images with the Furception VAE on MetaX C500."""

from tianyi.models.furception_vae.infer import load_model, main, reconstruct

if __name__ == "__main__":
    main(load_model, reconstruct)
