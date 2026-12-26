"""Score 50 TIMIR photographs on MLU590 with the ImgEdit Judge."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.imgedit.evaluate_MLU590 import main

    main(benchmark="timir_lowlight", description=__doc__, settings="config.json")
