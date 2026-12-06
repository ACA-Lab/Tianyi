"""Sample digits from the unconditional MNIST diffusion model."""

import argparse
import json
from pathlib import Path

import torch

from tianyi.models.unconditional_ddpm import load_flat_pipeline


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    pipe = load_flat_pipeline(config["repo_id"], config["revision"], device=device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for seed in range(args.seed, args.seed + args.count):
        image = pipe(
            generator=torch.Generator(device).manual_seed(seed),
            num_inference_steps=config["num_inference_steps"],
        ).images[0]
        image.convert("RGB").save(args.output_dir / f"seed-{seed}.png")


if __name__ == "__main__":
    main()
