"""Evaluate outfit transfer on MLU590 with VITON-HD references."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.imgedit.evaluate_MLU590 import main

    main(benchmark="viton_hd_edit", description=__doc__, settings="viton.json")
