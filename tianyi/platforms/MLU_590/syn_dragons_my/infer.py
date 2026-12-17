"""Decode a shape and RGB condition into a dragon egg on MLU590."""

from tianyi.models.syn_dragons_my.infer import load_model, main
from tianyi.platforms.MLU_590.precision import set_precision


def load_decoder():
    set_precision(convolution_tf32=False)
    return load_model().to("mlu:0")


if __name__ == "__main__":
    main(load_decoder)
