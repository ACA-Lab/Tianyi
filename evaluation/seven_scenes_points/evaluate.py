"""Evaluate two-view point maps against Kinect depth from 7-Scenes Chess."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("seven_scenes_points", __doc__, profile="a100-cu124-slam3r")
