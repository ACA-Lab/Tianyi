"""Restore the 100 REDS frames with one SeedVR2 checkpoint."""

import argparse
from importlib import import_module
from pathlib import Path

from evaluation.reds_seedvr.data import frame_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("standard", "sharp"), required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    parser.add_argument(
        "--model-package",
        choices=("tianyi.models", "tianyi.platforms.MLU_590"),
        default="tianyi.models",
    )
    args = parser.parse_args()
    infer = import_module(f"{args.model_package}.seedvr2_7b.infer")
    frames = frame_paths("input")
    output = args.output_dir / args.variant
    output.mkdir(parents=True, exist_ok=True)
    restored = infer.restore_sequence(infer.load_model(args.variant), frames, seed=42)
    for path, image in zip(frames, restored, strict=True):
        image.save(output / path.name)


if __name__ == "__main__":
    main()
