"""Run Pusa V1 on one Ascend 910B."""

import torch

from tianyi.models.pusa_v1.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    torch.set_num_threads(4)
    main(device="npu")
