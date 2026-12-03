"""Run the archived eight-frame Sintel diagnostic on one A100."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("sintel_motioncrafter", __doc__, profile="a100-cu124-motioncrafter")
