"""Colorize 50 Pepper&Carrot pages and score them with ImgEdit Judge on MLU590."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.imgedit.evaluate_MLU590 import main

    main(
        benchmark="cobra_colorization",
        description=__doc__,
        dataset_options=("--cobra",),
    )
