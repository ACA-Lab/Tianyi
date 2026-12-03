"""Deblur RGB photographs with the three-stage MAXIM GoPro SavedModel."""

import argparse
import json
from pathlib import Path

from PIL import Image

from tianyi.models.maxim import load_saved_model, restore_image


def load_model():
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    return load_saved_model(config["snapshot"])


def deblur(model, image):
    return restore_image(model, image)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    model = load_model()
    with Image.open(args.image) as image:
        result = deblur(model, image)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output)


if __name__ == "__main__":
    main()
