"""Evaluate PIQA using llama.cpp's multiple-choice token normalization."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("piqa_token", __doc__, profile="a100-cu124-llama-b4132")
