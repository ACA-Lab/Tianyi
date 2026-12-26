"""Capture CogVideoX VBench initial noise on A100."""

import argparse
import json
from pathlib import Path

import torch

NOISE_SHAPES = {
    "cogvideox_disney_4000": (1, 13, 16, 40, 60),
    "zai_cogvideox_15_5b": (1, 22, 16, 96, 170),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=NOISE_SHAPES, default="cogvideox_disney_4000"
    )
    args = parser.parse_args()
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    output = Path("/outputs/a100-noise")
    output.mkdir(parents=True, exist_ok=True)
    for fixture in fixtures:
        seed = fixture["seed"]
        generator = torch.Generator("cuda:0").manual_seed(seed)
        noise = torch.randn(
            NOISE_SHAPES[args.model],
            device="cuda:0",
            generator=generator,
            dtype=torch.bfloat16,
        )
        torch.save(noise.cpu(), output / f"{seed}.pt")


if __name__ == "__main__":
    main()
