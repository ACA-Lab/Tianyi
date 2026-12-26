"""Save the packed BF16 latents from an A100 for paired CenKreChro evaluation."""

import argparse
from pathlib import Path

import torch
from diffusers import FluxPipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full", action="store_true", help="Use all 553 GenEval prompts"
    )
    count = 553 if parser.parse_args().full else 100
    output = Path("/outputs/a100-noise")
    output.mkdir(parents=True, exist_ok=True)
    for seed in range(42, 42 + count):
        generator = torch.Generator("cuda:0").manual_seed(seed)
        noise = torch.randn(
            (1, 16, 128, 128),
            generator=generator,
            device="cuda:0",
            dtype=torch.bfloat16,
        )
        packed = FluxPipeline._pack_latents(noise, 1, 16, 128, 128)
        torch.save(packed.cpu(), output / f"{seed}.pt")


if __name__ == "__main__":
    main()
