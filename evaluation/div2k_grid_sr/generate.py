"""Reconstruct the nine image patches per DIV2K validation pair."""

import argparse
from importlib import import_module
from pathlib import Path

from evaluation.div2k_grid_sr.data import patches


def main(*, model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    args = parser.parse_args()
    infer = import_module(f"{model_package}.{args.model}.infer")
    session = infer.load_model()
    for name, patch, _ in patches():
        infer.upscale(session, patch).save(args.output_dir / f"{name}.png")


if __name__ == "__main__":
    main()
