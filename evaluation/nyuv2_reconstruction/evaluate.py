"""Evaluate vision-tokenizer reconstruction on 100 NYUv2 RGB frames."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("nyuv2_reconstruction", __doc__, profile="a100-cu124-emu35")
