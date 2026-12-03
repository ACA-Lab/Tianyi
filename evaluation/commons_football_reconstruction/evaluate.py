"""Evaluate RGB reconstruction on 42 Wikimedia Commons football portraits."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run(
        "commons_football_reconstruction",
        __doc__,
        profile="a100-cu124-diffusers039-skimage",
    )
