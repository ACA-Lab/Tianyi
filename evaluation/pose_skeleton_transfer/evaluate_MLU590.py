"""Score Klein RefControl on 50 skeleton-guided portrait edits on MLU590."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.imgedit.evaluate_MLU590 import main

    main(
        benchmark="pose_skeleton_transfer",
        description=__doc__,
        dataset_options=("--dwpose-cpu",),
    )
