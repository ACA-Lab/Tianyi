"""Reconstruct an RGB image with Furception VAE on MLU590."""

from functools import partial

from tianyi.models.furception_vae.infer import load_model as load_vae
from tianyi.models.furception_vae.infer import reconstruct as reconstruct_rgb
from tianyi.models.vae_reconstruction import main
from tianyi.platforms.MLU_590.precision import set_precision

reconstruct = partial(reconstruct_rgb, device="mlu:0")


def load_model():
    set_precision()
    return load_vae(device="mlu:0")


if __name__ == "__main__":
    main(load_model, reconstruct)
