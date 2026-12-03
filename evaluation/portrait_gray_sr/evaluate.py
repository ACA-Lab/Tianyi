"""Evaluate grayscale 3× super-resolution on 96 Commons portrait crops."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("portrait_gray_sr", __doc__, profile="a100-cu124-tensorflow217")
