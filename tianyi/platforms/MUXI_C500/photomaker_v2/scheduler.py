"""Match the A100 image's CPU square roots for SDXL Euler schedules."""

from functools import wraps

import numpy as np
import torch

from .operators import tables


def install_scheduler(scheduler):
    offsets = tables()["sqrt"].numpy()
    alpha = scheduler.alphas_cumprod.numpy()
    variance = (1 - alpha) / alpha
    # Powers of four have the same rounding pattern for a given mantissa.
    index = (variance.view(np.int32) - (127 << 23)) & 0xFFFFFF
    sigmas = np.sqrt(variance.astype(np.float64)).astype(np.float32)
    sigmas.view(np.int32)[:] += offsets[index]
    original = scheduler.set_timesteps

    @wraps(original)
    def set_timesteps(*args, **kwargs):
        original(*args, **kwargs)
        steps = scheduler.timesteps.cpu().long()
        scheduler.sigmas[:-1].copy_(torch.from_numpy(sigmas)[steps])

    scheduler.set_timesteps = set_timesteps
