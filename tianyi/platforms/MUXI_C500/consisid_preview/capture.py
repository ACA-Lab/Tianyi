"""Capture the A100 frequencies for the ConsisID timestep embedding."""

import math

import numpy as np
import torch

if __name__ == "__main__":
    half_dim = 1536
    exponent = -math.log(10000) * torch.arange(
        half_dim, device="cuda", dtype=torch.float32
    )
    frequencies = torch.exp(exponent / half_dim)
    np.save("/outputs/consisid-frequencies.npy", frequencies.cpu().numpy())
