"""Measure ImageReward pairwise preference accuracy on the official test split."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("image_reward", __doc__, profile="a100-cu124-image-reward")
