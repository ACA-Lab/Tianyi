"""Evaluate caption and structure conditioning on 100 COCO 2014 validation images."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("coco_person_control", __doc__, profile="a100-cu124-py310")
