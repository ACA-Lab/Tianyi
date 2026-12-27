"""Reconstruct an image with the Furception VAE on Ascend 910B."""

from functools import partial

from tianyi.models.furception_vae.infer import reconstruct
from tianyi.models.vae_reconstruction import main
from tianyi.platforms.Ascend_910B.vae import load_vae

load_model = partial(load_vae, "furception_vae")


if __name__ == "__main__":
    main(load_model, reconstruct)
