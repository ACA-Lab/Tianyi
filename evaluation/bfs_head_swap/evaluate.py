"""Evaluate BFS Head Swap on the 50 frozen Syn-Vis portrait pairs."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(benchmark="synvis_faces", settings="synvis.json")
