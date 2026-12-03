"""Evaluate Human3R camera poses on the first 16 TUM walking_xyz frames."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("tum_walking", __doc__)
