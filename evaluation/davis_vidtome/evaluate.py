"""Measure CLIP editing alignment on 15 DAVIS video clips."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("davis_vidtome", __doc__, profile="a100-cu124-vidtome")
