"""Restore a sequence of RGB frames with SeedVR2 7B at four times the resolution."""

import argparse
import json
from pathlib import Path

from PIL import Image

from tianyi.models.seedvr2 import load, restore


def load_model(variant):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    return load(config, config["checkpoints"][variant])


def restore_sequence(model, frames, *, seed):
    """Run overlapping five-frame windows and retain the first prediction at each boundary."""
    for start in range(0, max(1, len(frames) - 1), 4):
        window = []
        for path in frames[start : start + 5]:
            with Image.open(path) as image:
                window.append(image.convert("RGB"))
        nframes = len(window)
        window.extend([window[-1]] * (5 - nframes))
        restored = restore(model, window, seed + start // 4)
        first = 0 if start == 0 else 1
        yield from restored[first:nframes]


def main(variants=("standard", "sharp")):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--frames",
        required=True,
        type=Path,
        help="Directory of input PNGs in filename order",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--variant", choices=variants, default="standard")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    frames = sorted(args.frames.glob("*.png"))
    if not frames:
        parser.error(f"No input PNGs in {args.frames}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = restore_sequence(load_model(args.variant), frames, seed=args.seed)
    for path, image in zip(frames, outputs, strict=True):
        image.save(args.output_dir / path.name)


if __name__ == "__main__":
    main()
