"""Animate a reference image with the two-stage LTX-Video 0.9.8 13B Distilled workflow."""

from pathlib import Path

import torch

from tianyi.models.ltx_video_098 import run

if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run(Path(__file__).parent, __doc__)
