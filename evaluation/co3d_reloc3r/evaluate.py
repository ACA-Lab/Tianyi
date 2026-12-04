"""Evaluate Reloc3r-512 on the frozen 25-scene CO3D subset."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("co3d_reloc3r", __doc__)
