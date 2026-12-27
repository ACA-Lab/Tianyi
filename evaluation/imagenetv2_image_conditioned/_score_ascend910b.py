from pathlib import Path

import torch

from evaluation.imagenetv2_image_conditioned.score import score
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    torch.set_num_threads(4)
    score(Path("/outputs"), device="npu:0")
