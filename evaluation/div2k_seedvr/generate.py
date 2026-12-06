"""Restore the frozen 16-pixel inputs and save the aligned 64-pixel references."""

import argparse
import random
from importlib import import_module
from pathlib import Path

from evaluation.div2k_sr.score import image_pairs


def crops():
    for position, (name, low, target) in enumerate(image_pairs(4)):
        seed = 42 + position
        rng = random.Random(seed)
        x, y = (
            rng.randrange((target.width - 64) // 4 + 1),
            rng.randrange((target.height - 64) // 4 + 1),
        )
        yield (
            name,
            seed,
            low.crop((x, y, x + 16, y + 16)),
            target.crop((4 * x, 4 * y, 4 * x + 64, 4 * y + 64)),
        )


def main(model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", default=Path("/outputs"), type=Path)
    args = parser.parse_args()
    infer = import_module(f"{model_package}.{args.model}.infer")
    model = infer.load_model()
    references, restored = (
        args.output_dir / name for name in ("reference", "restored")
    )
    references.mkdir(exist_ok=True)
    restored.mkdir(exist_ok=True)
    for name, seed, low, target in crops():
        target.save(references / f"{name}.png")
        infer.upscale(model, low, seed=seed).save(restored / f"{name}.png")


if __name__ == "__main__":
    main()
