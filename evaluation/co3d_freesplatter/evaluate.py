"""Evaluate FreeSplatter-S on the ten frozen CO3D image pairs."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("co3d_freesplatter", __doc__)
