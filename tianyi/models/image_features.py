"""Write one image embedding as a NumPy array."""

import argparse
from pathlib import Path

import numpy as np


def run_cli(encode, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    embedding = encode([args.image])[0]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, embedding)
