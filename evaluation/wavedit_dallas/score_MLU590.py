"""Extract MedicalNet features on MLU590 for the Dallas FID and KID."""

from pathlib import Path

import torch

from evaluation.wavedit_dallas.score import score
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    torch.backends.cnnl.benchmark = False
    score(Path("/outputs"), device="mlu:0")
