"""Capture A100 timestep frequencies and RMS rounding for LTX-2.3."""

import math

import numpy as np
import torch

from tianyi.platforms.MUXI_C500.aim_base.capture import offsets

if __name__ == "__main__":
    exponent = -math.log(10000) * torch.arange(128, dtype=torch.float32, device="cuda")
    np.savez_compressed(
        "/outputs/ltx23-crt.npz",
        frequency=torch.exp(exponent / 128).cpu().numpy(),
        rsqrt=offsets(127 << 23, 1 << 24, torch.rsqrt, lambda x: 1 / np.sqrt(x)),
    )
