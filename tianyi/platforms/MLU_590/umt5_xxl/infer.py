"""Reconstruct a masked span with UMT5 XXL on MLU590."""

from tianyi.models.t5_denoising import main
from tianyi.models.umt5_xxl.infer import load as load_checkpoint
from tianyi.platforms.MLU_590.precision import set_precision


def load():
    set_precision(convolution_tf32=False)
    return load_checkpoint("mlu")


if __name__ == "__main__":
    main(load)
