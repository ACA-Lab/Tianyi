"""Score 4× portrait reconstruction on the 96 Wikimedia Commons reference crops."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("commons_portraits", __doc__, profile="a100-cu124-portrait-sr")
