"""Rebuild the ten frozen COCO frames from their original validation JPEGs."""

import json
from pathlib import Path

from PIL import Image, ImageOps

from evaluation.coco_images import coco_sources

POSITIONS = (0, 2, 5, 8, 11, 14, 17, 20, 22, 24)


def fixtures():
    manifest = Path(__file__).resolve().parents[1] / "coco_control/samples.json"
    rows = json.loads(manifest.read_text())
    return [rows[position] for position in POSITIONS]


def crop(source):
    image = source.convert("RGB")
    portrait = image.height > image.width
    # The archived resampler processed the longer axis first.
    if portrait:
        image = image.transpose(Image.Transpose.TRANSPOSE)
    image = ImageOps.fit(image, (512, 512), Image.Resampling.LANCZOS)
    if portrait:
        image = image.transpose(Image.Transpose.TRANSPOSE)
    return image


def prepare(output):
    for row, path in coco_sources(output, fixtures()):
        with Image.open(path) as source:
            yield row, crop(source)
