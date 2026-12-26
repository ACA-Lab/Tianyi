"""Estimate camera poses from ordered images on MLU590."""

import torch

from tianyi.models.anysplat.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    # Match the author’s CroCo CUDA matmul setting.
    torch.backends.mlu.matmul.allow_tf32 = True
    main(device="mlu:0")
