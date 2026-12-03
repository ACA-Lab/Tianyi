"""Reconstruct and score the selected HY3D-Bench test object."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("hy3d_test_object", __doc__, profile="a100-cu124-hunyuan3d2")
