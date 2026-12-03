"""Score the Wav2Vec2 masked pretraining objective on 100 AISHELL-1 test recordings."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("aishell1_pretraining", __doc__, profile="a100-cu124-py310")
