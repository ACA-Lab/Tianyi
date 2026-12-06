"""Reconstruct 256 × 256 RGB images with VA-VAE on MLU590."""

from tianyi.models.vavae_imagenet256.infer import load_model as load
from tianyi.models.vavae_imagenet256.infer import main
from tianyi.platforms.MLU_590.precision import set_precision


def load_model():
    set_precision()
    return load(device="mlu:0")


if __name__ == "__main__":
    main(load_model)
