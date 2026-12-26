"""Extract Inception features on MLU590 for the Fauvism KID evaluation."""

from pathlib import Path

import torch

from evaluation.fauvism_kid.score import score
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    score(Path("/outputs"), device=torch.device("mlu:0"))
