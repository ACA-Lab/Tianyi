"""Score the recorded MonST3R single-frame NYUv2 depth proxy."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("nyuv2_repeated_frame", __doc__, profile="a100-cu124-monst3r")
