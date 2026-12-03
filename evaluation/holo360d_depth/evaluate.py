"""Evaluate DreamCube radial depth on three Holo360D test panoramas."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("holo360d_depth", __doc__)
