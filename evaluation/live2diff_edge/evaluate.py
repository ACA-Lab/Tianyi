"""Measure edge retention over 44 paired Live2Diff video frames."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("live2diff_edge", __doc__, profile="a100-cu124-live2diff")
