"""Preserve FP32 reductions and SiLU rounding in the Wan-Alpha time embedding."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch


@lru_cache
def table(key):
    path = Path("/assets/wan-alpha.npz")
    if not path.is_file():
        path = Path("/workspace/outputs/wan-alpha.npz")
    with np.load(path) as tables:
        return tables[key]


def silu(x):
    # Reproduce the A100 exponential's range reduction before the base-2 lookup.
    values = -x.numpy().astype(np.float64)
    scale, high, low = np.array([0x3BBB989D, 0x3FB8AA3B, 0x32A57060], np.uint32).view(
        np.float32
    )
    exponent = (
        np.floor((values * scale + 0.5).astype(np.float32).astype(np.float64) * 252)
        - 126
    )
    remainder = (values * high - exponent).astype(np.float32)
    fraction = (values * low + remainder).astype(np.float32)
    mantissas = table("exp2")
    index = np.floor(fraction.astype(np.float64) * len(mantissas)).astype(np.int64)
    carry, position = np.divmod(index, len(mantissas))
    exp = np.ldexp(mantissas[position], (exponent + carry).astype(np.int32))
    return x / (1 + torch.from_numpy(exp))


def reduce_linear(x, layer, lanes, *, serial=False):
    weight = layer.weight.cpu().float().reshape(layer.out_features, -1, lanes)
    values = x.float().reshape(-1, lanes)
    total = weight.new_zeros((layer.out_features, lanes))
    for i, value in enumerate(values):
        total.addcmul_(weight[:, i], value)
    if serial:
        result = total[:, 0]
        for i in range(1, lanes):
            result = result + total[:, i]
    else:
        while total.size(1) > 1:
            left, right = total.chunk(2, dim=1)
            total = left + right
        result = total[:, 0]
    return (result + layer.bias.cpu().float()).unsqueeze(0)


def time_embedding(model, t):
    t_device = t.device
    t = t.double().cpu()
    frequencies = torch.pow(
        10000,
        -torch.arange(model.freq_dim // 2, device="cpu").to(t).div(model.freq_dim // 2),
    )
    phases = torch.outer(t, frequencies)
    x = torch.cat((phases.cos(), phases.sin()), -1).float()
    first, _, last = model.time_embedding
    x = silu(reduce_linear(x, first, 16, serial=True))
    e = reduce_linear(x, last, 32)
    modulation = reduce_linear(silu(e), model.time_projection[1], 16)
    return e.to(t_device), modulation.unflatten(1, (6, model.dim)).to(t_device)
