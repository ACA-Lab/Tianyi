"""Encode text with the XLabs FLUX T5 encoder on MLU590."""

import torch

from tianyi.models.xlabs_xflux_text_encoders import infer
from tianyi.platforms.MLU_590.precision import set_precision


def load_encoder():
    set_precision()
    torch.set_num_threads(16)
    return infer.load_encoder(device="mlu:0")


if __name__ == "__main__":
    infer.main(load_encoder)
