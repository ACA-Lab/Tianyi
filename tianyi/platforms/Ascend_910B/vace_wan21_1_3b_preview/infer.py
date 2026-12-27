"""Generate a subject-conditioned video with VACE Preview on Ascend 910B."""

import torch

from tianyi.models.vace_wan21_1_3b_preview.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    main(torch.device("npu:0"))
