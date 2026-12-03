"""Evaluate pixelSplat on the author's RealEstate10K subset."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("re10k_subset", __doc__)
