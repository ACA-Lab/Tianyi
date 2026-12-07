"""Generate and score ETH3D depth maps inside the MLU590 image."""

import argparse
from importlib import import_module
from pathlib import Path

from .score import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default="omnivggt")
    model = parser.parse_args().model
    inference = import_module(f"tianyi.platforms.MLU_590.{model}.infer")
    run(inference, Path("/outputs"))
