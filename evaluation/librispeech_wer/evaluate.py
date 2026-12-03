"""Evaluate greedy CTC word error rate on the LibriSpeech test-clean split."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("librispeech_wer", __doc__, profile="a100-cu124-py310")
