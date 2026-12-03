"""Measure four-layer alpha recomposition on ten original NASA ISS075 photographs."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.text_benchmark import run

    run("iss075_layer_reconstruction", __doc__, profile="a100-cu124-qwen-layered")
