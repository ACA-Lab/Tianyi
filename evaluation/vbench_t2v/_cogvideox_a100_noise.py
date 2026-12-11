"""Capture the Disney 4000 VBench initial noise on A100."""

import json
from pathlib import Path

import torch


def main():
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    output = Path("/outputs/a100-noise")
    output.mkdir(parents=True, exist_ok=True)
    for fixture in fixtures:
        seed = fixture["seed"]
        generator = torch.Generator("cuda:0").manual_seed(seed)
        noise = torch.randn(
            (1, 13, 16, 40, 60),
            device="cuda:0",
            generator=generator,
            dtype=torch.bfloat16,
        )
        torch.save(noise.cpu(), output / f"{seed}.pt")


if __name__ == "__main__":
    main()
