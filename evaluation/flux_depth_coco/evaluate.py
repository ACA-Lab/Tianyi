"""Evaluate FLUX.1 Depth [dev] on its COCO validation subset."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("flux_depth_coco", __doc__, profile="a100-cu124-image-gen-aux")
