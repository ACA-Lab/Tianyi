"""Run NVIDIA PixelDiT-XL on MLU590."""

import torch
import torch_mlu  # noqa: F401

from tianyi.models.pixeldit_xl_imagenet256.infer import main

if __name__ == "__main__":
    torch.set_float32_matmul_precision("medium")
    main(device="mlu")
