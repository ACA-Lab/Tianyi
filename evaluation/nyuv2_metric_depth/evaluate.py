"""Evaluate metric depth on the first 100 official NYUv2 test frames."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("nyuv2_metric_depth", __doc__, profile="a100-cu124-da3")
