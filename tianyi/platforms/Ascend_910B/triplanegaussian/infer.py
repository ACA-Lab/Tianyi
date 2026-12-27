"""Reconstruct a mesh with TriplaneGaussian and Point-E on Ascend 910B."""

import math
from unittest.mock import patch

import torch
import torch.nn.functional as F

from tianyi.models.triplanegaussian import infer
from tianyi.platforms.Ascend_910B.device import use_fp32

native_gelu = F.gelu


def gelu(input, approximate="none"):
    if (
        input.device.type == "npu"
        and input.dtype == torch.float32
        and approximate == "none"
    ):
        return (input * 0.5) * (1 + torch.erf(input * math.sqrt(0.5)))
    return native_gelu(input, approximate=approximate)


def reconstruct(samples):
    use_fp32()
    torch.npu.set_option({"ACL_PRECISION_MODE": "must_keep_origin_dtype"})
    with patch.object(F, "gelu", gelu):
        infer.reconstruct(samples, device=torch.device("npu:0"))


if __name__ == "__main__":
    infer.main(run=reconstruct)
