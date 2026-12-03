"""Score LTX pose control on 15 DAVIS validation windows."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("davis_pose", __doc__, profile="a100-cu124-davis-pose")
