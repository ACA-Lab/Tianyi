"""Score 64 × 64 Set14 center patches with their paired 4× references."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("set14_center_sr", __doc__, profile="a100-cu124-ort1192")
