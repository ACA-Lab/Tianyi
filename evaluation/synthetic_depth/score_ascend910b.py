import argparse
from pathlib import Path

import torch

from evaluation.synthetic_depth.score import score

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--authored", action="store_true", help="Score against the authored depth maps"
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    score(Path("/outputs"), zoe=not args.authored, device="cpu")
