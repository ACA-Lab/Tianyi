from pathlib import Path

import torch

from evaluation.synthetic_depth.score import score

if __name__ == "__main__":
    torch.set_num_threads(4)
    score(Path("/outputs"), zoe=True, device="cpu")
