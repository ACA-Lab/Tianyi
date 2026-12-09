"""Evaluate PixelSmile on the 50 FFE-Bench expression cases."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.imgedit.evaluate_MLU590 import main

    main(benchmark="ffe_expression", dataset_options=("--clean-fid-parquet",))
