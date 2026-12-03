"""Evaluate single-image mesh reconstruction on GSO TABLEWARE_SET."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("gso_tableware", __doc__, profile="a100-cu124-openlrm")
