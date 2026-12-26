"""Reconstruct the nine image patches per DIV2K validation pair."""

import argparse
from importlib import import_module
from pathlib import Path

from evaluation.div2k_grid_sr.data import patches


def main(*, model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--platform", choices=("a100", "muxic500"), default="a100")
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    args = parser.parse_args()
    package = (
        "tianyi.platforms.MUXI_C500" if args.platform == "muxic500" else model_package
    )
    infer = import_module(f"{package}.{args.model}.infer")
    model = infer.load_model()
    for name, patch, _ in patches():
        infer.upscale(model, patch).save(args.output_dir / f"{name}.png")


if __name__ == "__main__":
    main()
