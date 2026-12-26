"""Score 50 projected panorama edits with the ImgEdit Judge on MLU590."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.imgedit.evaluate_MLU590 import main

if __name__ == "__main__":
    main(
        benchmark="imgedit_erp",
        description=__doc__,
        dataset_options=("--erp-projection",),
    )
