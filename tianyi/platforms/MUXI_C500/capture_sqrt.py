"""Export FP32 square-root rounding on the A100 host (EPYC 7742, PyTorch 2.6)."""

import json

import numpy as np
import torch

if __name__ == "__main__":
    # All four pipelines use the 1,000-step scaled-linear beta schedule.
    betas = torch.linspace(0.00085**0.5, 0.012**0.5, 1000, dtype=torch.float32) ** 2
    alphas = (1 - betas).cumprod(0)
    ratios = (1 - alphas) / alphas
    reference = ratios.sqrt().numpy()
    values = ratios.numpy()
    nearest = np.sqrt(values.astype(np.float64)).astype(np.float32)
    rounding = {
        "down": values[reference < nearest].tolist(),
        "up": values[reference > nearest].tolist(),
    }
    print(json.dumps(rounding, indent=2))
