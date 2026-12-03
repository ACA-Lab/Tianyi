"""Evaluate two Align3R point maps against valid Kinect measurements."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("seven_scenes_valid_depth", __doc__, profile="a100-cu124-align3r")
