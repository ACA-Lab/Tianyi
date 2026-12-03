"""Measure 7-Scenes reference depth from an eight-view reconstruction."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("seven_scenes_reference", __doc__, profile="a100-cu124-mv-dust3r")
