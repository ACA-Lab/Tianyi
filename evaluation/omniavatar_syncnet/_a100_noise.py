"""Capture A100 BF16 initial noise for the OmniAvatar LibriSpeech fixtures."""

import hashlib
import json
from pathlib import Path

import torch

ANCHOR = "2dc20a1bf350515cec891939c19fa667ddf3d7dbf460dfcc314cd2610b50034b"


def main():
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    output = Path("/outputs/a100-noise")
    output.mkdir(parents=True, exist_ok=True)
    for position in range(len(fixtures["clips"])):
        seed = 42 + position
        generator = torch.Generator("cuda:0").manual_seed(seed)
        noise = torch.randn(
            (1, 16, 15, 90, 90),
            device="cuda:0",
            dtype=torch.bfloat16,
            generator=generator,
        ).cpu()
        if seed == 42:
            digest = hashlib.sha256(noise.view(torch.uint8).numpy().tobytes())
            if digest.hexdigest() != ANCHOR:
                raise ValueError("A100 random stream differs from the verified seed 42")
        torch.save(noise, output / f"{seed}.pt")


if __name__ == "__main__":
    main()
