"""Reconstruct an RGB image with the FLUX.2 small decoder on MLU590."""

from functools import partial

from tianyi.models.flux2_small_decoder import infer
from tianyi.models.sr_cli import main
from tianyi.platforms.MLU_590.precision import set_precision

reconstruct = partial(infer.reconstruct, device="mlu:0")


def load_model():
    set_precision()
    return infer.load_model(device="mlu:0")


if __name__ == "__main__":
    main(load_model, reconstruct, __doc__)
