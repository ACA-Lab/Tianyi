"""Evaluate 4× RGB super-resolution on 96 Commons portraits."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("portrait_sr", __doc__)
