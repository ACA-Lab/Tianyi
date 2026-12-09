"""Evaluate VGGT camera poses on the 50-scene CO3D test subset."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("co3d_pose", __doc__, split_stages=True)
