"""Evaluate mannequin-guided portrait edits on MLU590."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.imgedit.evaluate_MLU590 import main

    main(benchmark="matching_pose", description=__doc__, settings="matching_pose.json")
