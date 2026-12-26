"""Apply the archived FP32 matmul and convolution settings on MLU590."""

import torch
import torch_mlu  # noqa: F401


def set_precision(*, convolution_tf32=True):
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = convolution_tf32
