"""Run Terra's deterministic implicit sampler."""

import numpy as np
import torch
from PIL import Image


@torch.no_grad()
def sample(model, noisy, steps, low, high):
    device = noisy.device
    start = torch.arccos(torch.tensor(high, device=device, dtype=torch.float32))
    end = torch.arccos(torch.tensor(low, device=device, dtype=torch.float32))
    step_size = 1.0 / steps
    for step in range(steps):
        time = (
            torch.ones((1, 1, 1, 1), device=device, dtype=torch.float32)
            - step * step_size
        )
        angle = start + time * (end - start)
        noise, signal = torch.sin(angle), torch.cos(angle)
        residual = model(noisy, noise**2)
        image = (noisy - noise * residual) / signal
        next_angle = start + (time - step_size) * (end - start)
        noisy = torch.cos(next_angle) * image + torch.sin(next_angle) * residual

    pixels = image[0, 0].detach().float().cpu().numpy()
    if not np.isfinite(pixels).all():
        raise ValueError("Terra generated a non-finite heightmap")
    return Image.fromarray(np.clip((pixels + 1) * 127.5, 0, 255).astype(np.uint8))
