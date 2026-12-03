"""Evaluate both InvSR noise predictors on the complete 96-image portrait set."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("invsr", __doc__, profile="a100-cu124-invsr")
