"""Evaluate Fast3R camera poses over the 50 frozen CO3D scenes."""

from evaluation.text_benchmark import run

if __name__ == "__main__":
    run("co3d_fast3r", __doc__, profile="a100-cu124-fast3r")
