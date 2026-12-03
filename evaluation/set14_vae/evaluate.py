"""Evaluate the Furception VAE on the 14 Set14 HR center crops."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("set14_vae", __doc__, profile="a100-cu124-py310")
