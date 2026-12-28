"""Evaluate the default FP32 GELU with erf on Ascend."""

import math

import torch
import torch.nn.functional as F

native_gelu = F.gelu


def gelu(input, approximate="none"):
    if (
        input.device.type == "npu"
        and input.dtype == torch.float32
        and approximate == "none"
    ):
        return (input * 0.5) * (1 + torch.erf(input * math.sqrt(0.5)))
    return native_gelu(input, approximate=approximate)
