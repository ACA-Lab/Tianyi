"""Evaluate relative depth on two RGB-D frames from the 7-Scenes Chess test sequence."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("seven_scenes_depth", __doc__, profile="a100-cu124-stream3r")
