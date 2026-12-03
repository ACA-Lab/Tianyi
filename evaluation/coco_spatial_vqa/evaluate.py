"""Evaluate vertical body-joint relations on COCO val2014."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("coco_spatial_vqa", __doc__, profile="a100-cu124-autoawq-vqa")
