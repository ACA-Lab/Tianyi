"""Evaluate DINOv3 nearest-neighbor land-cover classification on EuroSAT RGB."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("eurosat_knn", __doc__, profile="a100-cu124-eurosat")
