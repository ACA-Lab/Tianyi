"""Evaluate VGGSfM camera poses across the frozen 50-scene CO3D subset."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("co3d_vggsfm", __doc__)
