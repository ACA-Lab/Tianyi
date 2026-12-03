"""Evaluate StreamVGGT on one continuous stream of 15 ETH3D views."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("eth3d_stream_depth", __doc__, profile="a100-cu124-streamvggt")
