"""Restore the 100 REDS frames with one SeedVR2 checkpoint."""

import argparse
from pathlib import Path

from evaluation.reds_seedvr.data import frame_paths
from tianyi.models.seedvr2_7b.infer import load_model, restore_sequence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("standard", "sharp"), required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    args = parser.parse_args()
    frames = frame_paths("input")
    output = args.output_dir / args.variant
    output.mkdir(parents=True, exist_ok=True)
    restored = restore_sequence(load_model(args.variant), frames, seed=42)
    for path, image in zip(frames, restored, strict=True):
        image.save(output / path.name)


if __name__ == "__main__":
    main()
