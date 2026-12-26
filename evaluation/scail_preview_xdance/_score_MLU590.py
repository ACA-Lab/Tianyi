"""Score the SCAIL Preview clips with FP32 DINO on MLU590."""

from pathlib import Path

import torch

from evaluation.xdance_video_control._score import score
from evaluation.xdance_video_control._score_MLU590 import check_video
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    torch.mlu.set_device(0)
    set_precision(convolution_tf32=False)
    score(Path("/outputs"), device="mlu:0", check_video=check_video)
