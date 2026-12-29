"""Animate a reference image with Pusa Wan2.2 V1 on Ascend 910B."""

import torch

from tianyi.models.pusa_wan22_v1.infer import main
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    with torch.inference_mode(), cpu_generator():
        main(device="npu:0")
