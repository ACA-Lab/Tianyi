"""Run all 110 questions in NVIDIA's official RoboVQA subset."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("robovqa", __doc__, profile="a100-cu124-cosmos-reason1")
