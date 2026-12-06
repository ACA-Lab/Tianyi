"""Generate a native O-Voxel mesh on MLU590."""

import argparse
from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from tianyi.models.trellis2_4b.infer import generate, load_model


def run(image, output):
    generate(load_model(device=torch.device("mlu:0")), image, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.image, args.output)


if __name__ == "__main__":
    main()
