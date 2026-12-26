"""Generate native 512 × 512 RGB butterfly images from seeded Gaussian noise."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from tianyi.models.huggingnft_gan import load_generator


def initial_noise(seed, dimension, device):
    rng = torch.Generator(device).manual_seed(seed)
    return torch.randn(1, dimension, device=device, generator=rng)


@torch.inference_mode()
def main(device="cuda", sample_noise=initial_noise):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    model, dimension = load_generator(config["repo_id"], config["revision"], device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for i in range(args.count):
        latent = sample_noise(args.seed + i, dimension, device)
        image = model(latent).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        Image.fromarray((image * 255).astype(np.uint8)).convert("RGB").save(
            args.output_dir / f"{i:04d}.png"
        )


if __name__ == "__main__":
    main()
