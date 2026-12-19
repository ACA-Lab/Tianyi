"""Restore 50 degraded portraits on MLU590 and score them with ImgEdit Judge."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.imgedit.evaluate_MLU590 import main

    main(benchmark="pmrf_faces", description=__doc__, dataset_options=("--pmrf",))
