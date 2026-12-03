"""Generate and score the 100 ImageNetV2 input images for Lambda PLMS."""

import argparse
from pathlib import Path

from evaluation.imagenetv2_image_variations.evaluate import evaluate

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/sd_image_conditioned/imagenetv2_conditioned100"),
    )
    evaluate(
        parser.parse_args().output_dir,
        ROOT / "tianyi/models/sd_image_conditioned",
        "a100-cu124-sd-image-conditioned",
        "evaluation.imagenetv2_image_conditioned",
    )


if __name__ == "__main__":
    main()
