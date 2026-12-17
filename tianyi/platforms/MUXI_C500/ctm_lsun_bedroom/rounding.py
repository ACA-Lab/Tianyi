"""Apply A100 function rounding to FP32 operations in Sony CTM."""

import json
import math
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import silu as torch_silu

ASSETS = Path("/assets/ctm")
TRIG = ASSETS / "r1897t"


@lru_cache
def table(name):
    if name == "rsqrt":
        return np.fromfile(ASSETS / "rsqrt.raw", dtype=np.int8)
    if name in ("ex2", "positive"):
        path = ASSETS / ("ex2" if name == "ex2" else "pos")
        rows = json.loads(path.with_suffix(".json").read_text())
    else:
        path = TRIG / name
        rows = [
            row
            for row in json.loads((TRIG / "record.json").read_text())
            if row[0] == name
        ]
    values = np.empty((len(rows), 1 << 23), dtype=np.int8)
    with path.with_suffix(".z").open("rb") as stream:
        for block, row in zip(values, rows, strict=True):
            block[:] = np.frombuffer(
                zlib.decompress(stream.read(row[-1])), dtype=np.int8
            )
    return values.ravel()


def adjust(result, x, name, exponent, mask=True):
    offsets = table(name)
    indices = np.abs(x).view(np.int32) - ((exponent + 127) << 23)
    active = mask & (indices >= 0) & (indices < len(offsets))
    result.view(np.int32)[active] += offsets[indices[active]]
    return result


def silu(value, inplace=False):
    if value.dtype != torch.float32:
        return torch_silu(value.cpu(), inplace=inplace).to(value.device)
    x = value.detach().cpu().numpy()
    y = x / (1 + np.exp(-x.astype(np.float64)).astype(np.float32))
    adjust(y, x, "pos", -14, x >= 0)
    adjust(y, x, "neg", -14, x < 0)
    return torch.from_numpy(y).to(value.device)


def timestep_embedding(timesteps, dim, max_period=10000):
    half = dim // 2
    logs = -math.log(max_period) * torch.arange(half, dtype=torch.float32) / half
    frequency = logs.double().exp().float()
    offsets = json.loads((ASSETS / "exp.json").read_text())[str(half)]
    frequency.view(torch.int32).add_(torch.tensor(offsets, dtype=torch.int32))
    x = (timesteps[:, None].float().cpu() * frequency[None]).numpy()
    values = [
        adjust(fn(x.astype(np.float64)).astype(np.float32), x, name, -4)
        for fn, name in [(np.cos, "cos"), (np.sin, "sin")]
    ]
    return torch.from_numpy(np.concatenate(values, axis=-1)).to(timesteps.device)


def exp2(x):
    y = np.exp2(x.astype(np.float64)).astype(np.float32)
    adjust(y, x, "ex2", -26, (x <= -(2**-26)) & (x >= -125))
    return adjust(y, x, "positive", -27, x >= 2**-27)


def inverse(x):
    y = (1 / x.astype(np.float64)).astype(np.float32)
    # The final exponent block stores reciprocals indexed by the mantissa.
    y.view(np.int32)[:] += table("ex2")[(33 << 23) + (x.view(np.int32) & 0x7FFFFF)]
    return y


def rsqrt(x):
    y = (1 / np.sqrt(x.astype(np.float64))).astype(np.float32)
    indices = (x.view(np.int32) - (127 << 23)) & 0xFFFFFF
    y.view(np.int32)[:] += table("rsqrt")[indices]
    return y
