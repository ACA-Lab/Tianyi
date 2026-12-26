"""Evaluate a BFS head-swap workflow on the 50 frozen Syn-Vis portrait pairs."""

from pathlib import Path

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(
        benchmark="synvis_faces",
        ascend=True,
        settings=Path(__file__).resolve().with_name("synvis.json"),
    )
