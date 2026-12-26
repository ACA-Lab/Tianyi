"""Evaluate the BFS head-swap workflow on the 50 frozen Syn-Vis pairs."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.imgedit.evaluate_MLU590 import main

    main(
        benchmark="synvis_faces",
        settings=Path(__file__).resolve().with_name("synvis.json"),
    )
