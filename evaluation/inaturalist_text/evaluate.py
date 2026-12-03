"""Evaluate image-to-text and text-to-image retrieval on 100 flower species."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("inaturalist_text", __doc__, profile="a100-cu124-py310")
