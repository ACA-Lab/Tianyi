"""Capture the FP32 initial noise for Nunchaku Z-Image-Turbo on A100."""

import argparse
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Capture all 553 prompts")
    count = 553 if parser.parse_args().full else 100
    output = Path("/outputs/a100-noise")
    output.mkdir(parents=True, exist_ok=True)
    for seed in range(42, 42 + count):
        generator = torch.Generator("cuda:0").manual_seed(seed)
        noise = torch.randn(
            (1, 16, 96, 96),
            generator=generator,
            device="cuda:0",
            dtype=torch.float32,
        )
        torch.save(noise.cpu(), output / f"{seed}.pt")


if __name__ == "__main__":
    main()
