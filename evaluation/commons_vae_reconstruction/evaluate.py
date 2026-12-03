"""Measure FP32 VAE reconstruction on 96 Wikimedia Commons portraits."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("commons_vae_reconstruction", __doc__, profile="a100-cu124-portrait-sr")
