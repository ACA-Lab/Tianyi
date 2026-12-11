"""Capture the A100 noise sequence for the 15 FlashTalk fixtures."""

import json
from pathlib import Path

import torch


def main():
    fixture = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    output = Path("/outputs/a100-noise")
    output.mkdir(parents=True, exist_ok=True)
    for position in range(len(fixture["clips"])):
        seed = 42 + position
        generator = torch.Generator("cuda:0").manual_seed(seed)
        # The initial latent is BF16. The FP32 timestep promotes the remaining draws.
        dtypes = [torch.bfloat16] + [torch.float32] * 4
        tensors = [
            torch.randn(
                (16, 9, 90, 52), dtype=dtype, device="cuda:0", generator=generator
            ).cpu()
            for dtype in dtypes
        ]
        torch.save(tensors, output / f"{seed}.pt")


if __name__ == "__main__":
    main()
