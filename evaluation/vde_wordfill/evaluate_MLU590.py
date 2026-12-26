"""Evaluate the 50 VDEBench document edits on MLU590."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.imgedit.evaluate_MLU590 import main

    main(
        benchmark="vde_wordfill",
        description=__doc__,
        dataset_options=("--vde-wordfill-inputs",),
    )
