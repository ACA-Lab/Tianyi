"""Run a super-resolution model on one low-resolution image."""

import argparse
from pathlib import Path

from PIL import Image


def main(load_model, upscale, description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = load_model()
    with Image.open(args.image) as image:
        result = upscale(model, image)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output)
