"""Reconstruct a mesh with TriplaneGaussian and Point-E on Ascend 910B."""

from unittest.mock import patch

import torch
import torch.nn.functional as F

from tianyi.models.triplanegaussian import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.gelu import gelu


def reconstruct(samples):
    use_fp32()
    torch.npu.set_option({"ACL_PRECISION_MODE": "must_keep_origin_dtype"})
    with patch.object(F, "gelu", gelu):
        infer.reconstruct(samples, device=torch.device("npu:0"))


if __name__ == "__main__":
    infer.main(run=reconstruct)
