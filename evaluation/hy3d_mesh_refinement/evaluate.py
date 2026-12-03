"""Refine the HY3D-Bench baseline mesh and score it against the watertight reference."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("hy3d_mesh_refinement", __doc__)
