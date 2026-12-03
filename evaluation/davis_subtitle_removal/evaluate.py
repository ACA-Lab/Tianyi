"""Score CLEAR subtitle removal on 15 DAVIS validation clips."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("davis_subtitle_removal", __doc__, profile="a100-cu124-clear")
