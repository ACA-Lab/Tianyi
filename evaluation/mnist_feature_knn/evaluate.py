"""Evaluate DINOv3 digit retrieval on balanced MNIST train and test subsets."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("mnist_feature_knn", __doc__, profile="a100-cu124-diffusers036-tr456")
