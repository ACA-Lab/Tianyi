"""Evaluate the Fashion-TB outfits with the ImgEdit Judge on MLU590."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.imgedit.evaluate_MLU590 import main

    main(benchmark="fashion_tb", description=__doc__, settings="fashion_tb.json")
