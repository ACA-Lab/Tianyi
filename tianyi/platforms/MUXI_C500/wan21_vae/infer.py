"""Reconstruct RGB video frames with Wan 2.1 VAE on MetaX C500."""

from tianyi.models.wan21_vae.infer import SIZE, load_model, main, reconstruct

if __name__ == "__main__":
    main(load_model, reconstruct, SIZE)
