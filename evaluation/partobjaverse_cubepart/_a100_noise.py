"""Capture the benchmark's initial noise on one A100."""

import hashlib
from pathlib import Path

import torch


def main():
    generator = torch.Generator(device="cuda:0").manual_seed(42)
    noise = torch.randn(
        (8, 1024, 64), generator=generator, dtype=torch.float32, device="cuda:0"
    ).cpu()
    digest = hashlib.sha256(noise.numpy().tobytes()).hexdigest()
    expected = "d4d24921ebd18928c6ac7028edd8088e41601d5b4a159b3c9ce9396991e3d0c6"
    if digest != expected:
        raise ValueError("Use one A100 with 108 SMs and the shared CUDA 12.4 image")
    torch.save(noise, Path("/outputs/a100-initial-noise.pt"))


if __name__ == "__main__":
    main()
