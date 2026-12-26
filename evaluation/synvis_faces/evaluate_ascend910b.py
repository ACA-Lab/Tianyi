"""Evaluate two-reference image editing on selected Syn-Vis portraits."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(benchmark="synvis_faces", settings="synvis.json", ascend=True)
