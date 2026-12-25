"""Evaluate the 50 VDEBench word-fill tasks with ImgEdit Judge."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.imgedit.evaluate import main

    main(benchmark="vde_wordfill")
