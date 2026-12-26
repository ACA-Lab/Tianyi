"""Deblur RGB photographs with the three-stage MAXIM GoPro checkpoint on Ascend 910B."""

import argparse
import json
from pathlib import Path

from PIL import Image

from tianyi.platforms.Ascend_910B.maxim.restore import load, restore


def load_model():
    config = json.loads(
        (
            Path(__file__).resolve().parents[3] / "models/maxim_s3_gopro/config.json"
        ).read_text()
    )
    return load(config)


def deblur(model, image):
    return restore(model, image)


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
