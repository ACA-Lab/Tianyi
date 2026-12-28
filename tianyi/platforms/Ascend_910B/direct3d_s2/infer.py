"""Reconstruct a mesh with Direct3D-S2 on Ascend 910B."""

import os

from tianyi.models.direct3d_s2 import infer
from tianyi.platforms.Ascend_910B.device import use_fp32


def reconstruct(images, output, seed=42):
    os.environ.update(XFORMERS_DISABLED="1", TORCHDYNAMO_DISABLE="1")
    use_fp32()
    infer.reconstruct(images, output, seed, device="npu:0")


if __name__ == "__main__":
    infer.main(reconstruct)
