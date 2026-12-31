"""Run SVI 2.0 on Wan2.2 with BF16 weights and CPU rotary embeddings."""

import torch

from tianyi.models.svi_wan22.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    with torch.inference_mode():
        main(device="npu:0")
