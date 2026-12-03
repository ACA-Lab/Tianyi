"""Evaluate DSINE surface normals using 100 NYUv2 test frames."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("dsine_normals", __doc__, profile="a100-cu124-dsine")
