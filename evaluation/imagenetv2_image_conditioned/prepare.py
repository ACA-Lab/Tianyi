"""Prepare the ImageNetV2 subset selected with seed 1061."""

from pathlib import Path

from evaluation.imagenetv2_image_variations.prepare import prepare

if __name__ == "__main__":
    prepare(Path("/outputs"), Path(__file__).with_name("images.jsonl"))
