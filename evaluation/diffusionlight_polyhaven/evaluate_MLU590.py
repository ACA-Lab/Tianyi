"""Run DiffusionLight on the 50 Poly Haven images and score with ImgEdit Judge."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.imgedit.evaluate_MLU590 import main

    main(benchmark="diffusionlight_polyhaven", description=__doc__)
