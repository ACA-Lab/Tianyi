"""Sample ImageNet classes in request order with a separate seed for each label."""

import argparse
from pathlib import Path

from torchvision.utils import save_image


def main(load_model, generate, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--class-labels", type=int, nargs="+", required=True, metavar="LABEL"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for the first label, incremented for each image",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    components = load_model()
    args.output_dir.mkdir(exist_ok=True, parents=True)
    for i, label in enumerate(args.class_labels):
        image = generate(*components, label=label, seed=args.seed + i)
        save_image(
            image,
            args.output_dir / f"{i:03d}.png",
            nrow=1,
            normalize=True,
            value_range=(-1, 1),
        )
