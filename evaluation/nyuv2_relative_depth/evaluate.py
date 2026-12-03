"""Evaluate relative depth on the 100 matched NYUv2 and DSINE frames."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("nyuv2_relative_depth", __doc__, profile="a100-cu124-da3")
