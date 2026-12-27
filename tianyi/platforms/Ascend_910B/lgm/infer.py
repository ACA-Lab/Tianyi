"""Reconstruct LGM splats on the NPU with camera transforms on the CPU."""

import torch

from tianyi.models.lgm.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    main(torch.device("npu:0"), geometry_device=torch.device("cpu"))
