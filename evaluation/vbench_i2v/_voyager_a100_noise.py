"""Capture the Voyager VBench-I2V initial noise on A100."""

import json
from pathlib import Path

import torch


def main():
    spec = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    output = Path("/outputs/a100-noise")
    output.mkdir(parents=True, exist_ok=True)
    for fixture in spec["fixtures"]:
        seed = fixture["seed"]
        generator = torch.Generator("cuda:0").manual_seed(seed)
        noise = torch.randn(
            (1, 16, 13, 82, 72),
            device="cuda:0",
            generator=generator,
            dtype=torch.float16,
        )
        torch.save(noise.cpu(), output / f"{seed}.pt")


if __name__ == "__main__":
    main()
