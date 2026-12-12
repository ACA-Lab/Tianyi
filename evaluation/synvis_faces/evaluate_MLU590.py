"""Evaluate a two-image edit on the 50 Syn-Vis face pairs."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.imgedit.evaluate_MLU590 import main

    main(benchmark="synvis_faces", description=__doc__, settings="synvis.json")
