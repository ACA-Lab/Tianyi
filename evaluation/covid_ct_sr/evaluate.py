"""Score 4× reconstruction on 100 grayscale CT slices from Zenodo."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("covid_ct_sr", __doc__, profile="a100-cu124-medical-sr")
