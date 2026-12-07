"""Reconstruct masked spans with T5 v1.1 XL on MLU590."""

import torch

from tianyi.models.t5_denoising import main
from tianyi.models.t5_v11_xl.infer import load as load_checkpoint
from tianyi.platforms.MLU_590.precision import set_precision


def load():
    set_precision()
    torch.backends.cnnl.deterministic = True
    return load_checkpoint("mlu")


if __name__ == "__main__":
    main(load, max_new_tokens=128)
