"""Evaluate image deblurring on 100 evenly spaced paired GoPro test crops."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("gopro_deblur", __doc__, profile="a100-cu124-tensorflow217")
