"""Generate 64×64 images from seeded noise with ScoreSDE VE Shapes3D."""

import argparse
from pathlib import Path

import torch

from tianyi.models.score_sde import load_pipeline as load_score_sde


def load_pipeline(device="cuda:0"):
    return load_score_sde(
        "eurecom-ds/scoresdeve-ema-shapes3d-64",
        "c6966d261b161d4c2472f73f2554ba9b1fd23cf4",
        device,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=59500)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")

    pipe = load_pipeline()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for start in range(0, args.count, 4):
            indices = range(start, min(start + 4, args.count))
            generators = [
                torch.Generator(device="cpu").manual_seed(args.seed + i)
                for i in indices
            ]
            images = pipe(
                batch_size=len(generators),
                generator=generators,
                num_inference_steps=1000,
            ).images
            for index, image in zip(indices, images):
                image.convert("RGB").save(args.output_dir / f"{index:04d}.png")


if __name__ == "__main__":
    main()
