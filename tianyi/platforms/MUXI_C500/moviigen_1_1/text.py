"""Apply A100 softmax rounding to MoviiGen's masked T5 attention."""

from functools import lru_cache

import numpy as np
import torch


@lru_cache(maxsize=1)
def offsets():
    with np.load("/assets/photomaker.npz") as table:
        return table["exp"]


def probabilities(logits):
    x = logits.float().cpu().numpy()
    delta = x - x.max(axis=-1, keepdims=True)
    coeff = np.exp(delta.astype(np.float64)).astype(np.float32)
    within = (delta <= -(2**-26)) & (delta > -128)
    indices = (-delta[within]).view(np.int32) - (101 << 23)
    coeff.view(np.int32)[within] += offsets()[indices]
    # A100 assigns every 32nd key to the same warp lane.
    lanes = np.zeros((*x.shape[:-1], 32), dtype=np.float32)
    for start in range(0, x.shape[-1], 32):
        tile = coeff[..., start : start + 32]
        lanes[..., : tile.shape[-1]] += tile
    for width in (16, 8, 4, 2, 1):
        lanes = lanes[..., :width] + lanes[..., width:]
    return torch.from_numpy(coeff / lanes).to(logits)
