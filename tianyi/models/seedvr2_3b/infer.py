"""Restore a low-resolution image with the one-step SeedVR2 3B model."""

import argparse
import json
from pathlib import Path

from PIL import Image

from tianyi.models.seedvr2 import load, restore


def load_model():
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    return load(config, config["checkpoint"])


def upscale(model, image, *, seed):
    return restore(model, [image], seed)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    with Image.open(args.image) as image:
        result = upscale(load_model(), image, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output)


if __name__ == "__main__":
    main()
