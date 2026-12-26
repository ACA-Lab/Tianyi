"""Estimate relative camera pose from two images on MLU590."""

import torch
import torch_mlu  # noqa: F401

from tianyi.models.mast3r.infer import main

if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    main(device="mlu:0")
