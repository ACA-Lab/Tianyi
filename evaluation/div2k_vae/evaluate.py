"""Evaluate an SDXL autoencoder on the 100 DIV2K validation crops."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("div2k_vae", __doc__, profile="a100-cu124-py310")
