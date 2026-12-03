"""Run the reference-bounding-box HY3D-Bench case on one A100."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("hy3d_omni_bbox", __doc__, profile="a100-cu124-hunyuan3d-omni")
