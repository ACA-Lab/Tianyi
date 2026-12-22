"""FP16 projections and 64-channel attention on MetaX C500."""

import ctypes
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
import torch

_lib = ctypes.CDLL("/opt/tianyi/photomaker/operators.so")


def kernel(name, dimensions, pointers):
    op = getattr(_lib, name)
    op.argtypes = [ctypes.c_int] * dimensions + [ctypes.c_void_p] * (pointers + 1)
    op.restype = ctypes.c_int
    return op


_projection = kernel("project", 3, 3)
_attention = kernel("attention", 3, 5)
_causal = kernel("causal_attention", 1, 5)
_vision = kernel("vision", 1, 7)


def run(op, dims, *args):
    status = op(
        *dims, *(t.data_ptr() for t in args), torch.cuda.current_stream().cuda_stream
    )
    if status:
        raise RuntimeError(f"{op.__name__} failed with MACA status {status}")


@lru_cache
def tables():
    path = Path("/assets/photomaker.npz")
    with np.load(BytesIO(path.read_bytes())) as source:
        return {k: torch.from_numpy(source[k]) for k in source.files}


@lru_cache
def exponentials():
    corrections = tables()["ex2"]
    base = 101 << 23
    size = 0x43160000 - base
    y = torch.empty(size, device="cuda", dtype=torch.float32)
    for i in range(0, size, 1 << 23):
        end = min(i + (1 << 23), size)
        x = torch.arange(base + i, base + end, device="cuda", dtype=torch.int32).view(
            torch.float32
        )
        z = torch.exp2(-x.double()).float()
        if i < len(corrections):
            delta = corrections[i:end].to("cuda", dtype=torch.int32)
            z.view(torch.int32).add_(torch.where(x <= 125, delta, 0))
        y[i:end] = z
    return y


@lru_cache
def vision_corrections():
    values = tables()
    return values["attention_log"].cuda(), torch.cat(
        [values["exp"], values["log"]]
    ).cuda()


def project(x, weight):
    dim = x.size(-1)
    a = x.float().contiguous()
    b = weight.T.float().contiguous()
    y = torch.empty(
        (*x.shape[:-1], weight.size(0)), device=x.device, dtype=torch.float32
    )
    run(_projection, (x.numel() // dim, dim, weight.size(0)), a, b, y)
    return y


def attend(q, k, v, *, causal=False, vision=False):
    n = q.size(-2)
    if (
        q.size(-1) != 64
        or k.shape != v.shape
        or q.shape[:-2] != k.shape[:-2]
        or k.size(-1) != 64
    ):
        raise ValueError("PhotoMaker attention requires matching heads of size 64")
    query = q.float().contiguous()
    key = k.transpose(-1, -2).float().contiguous()
    value = v.float().contiguous()
    y = torch.empty_like(query)
    args = (query, key, value, y, exponentials())
    batch = query.numel() // (64 * n)
    if vision or causal:
        if n != (257 if vision else 77) or k.size(-2) != n:
            raise ValueError("Unexpected PhotoMaker encoder sequence length")
        if vision:
            run(_vision, (batch,), *args, *vision_corrections())
        else:
            run(_causal, (batch,), *args)
    else:
        run(_attention, (batch, n, k.size(-2)), *args)
    return y.half()
