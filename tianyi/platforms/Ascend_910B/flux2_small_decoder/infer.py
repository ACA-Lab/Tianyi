"""Reconstruct an image with the FLUX.2 full encoder and small decoder."""

from tianyi.models.flux2_small_decoder.infer import load_model as load
from tianyi.models.flux2_small_decoder.infer import reconstruct
from tianyi.models.sr_cli import main
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_model():
    use_fp32()
    return load("npu:0")


if __name__ == "__main__":
    main(load_model, reconstruct, __doc__)
