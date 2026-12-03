"""Run and score PiD on the official DIV2K bicubic 4× validation pairs."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("div2k_pid", __doc__)
