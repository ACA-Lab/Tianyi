"""Export the SD 1.5 timestep frequencies with A100 FP32 rounding."""

import math

import torch

if __name__ == "__main__":
    # AmbientMix uses the 320-channel sinusoidal embedding with no frequency shift.
    half = 160
    index = torch.arange(half, dtype=torch.float32, device="cuda")
    frequencies = (-math.log(10000) * index / half).exp()
    torch.save(frequencies.cpu(), "/outputs/ambientmix-frequencies.pt")
