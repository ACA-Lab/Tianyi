"""Generate and score the five VFusion3D GSO meshes on one A100."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("gso_vfusion", __doc__, profile="a100-cu124-3dtopia")
