"""BF16 projections for prompt prefill and single-token decoding."""

import ctypes
from pathlib import Path

import torch
from torch.nn import functional as F


def kernel(name, symbol, dimensions):
    library = ctypes.CDLL(str(Path("/opt/tianyi/ernie-image") / f"{name}.so"))
    fn = getattr(library, symbol)
    fn.argtypes = [ctypes.c_int] * dimensions + [ctypes.c_void_p] * 4
    fn.restype = ctypes.c_int
    return fn


_mma = kernel("mma8", "run", 4)
_gemv = kernel("gemv", "run_vec", 4)
_kv = kernel("kv", "run_kv", 0)


def launch(fn, x, weight, output, *dims):
    stream = torch.mlu.current_stream().mlu_stream
    code = fn(*dims, x.data_ptr(), weight.data_ptr(), output.data_ptr(), stream)
    if code:
        raise RuntimeError(f"{fn.__name__} failed with status {code}")


def matmul(x, weight, initial=None):
    width, inner = weight.shape
    rows = x.numel() // inner
    count = ((rows + 255) // 256) * 256
    lhs = x.reshape(rows, inner).float().T.contiguous()
    if count > rows:
        lhs = F.pad(lhs, (0, count - rows)).contiguous()
    if initial is None:
        out = lhs.new_empty((width, count))
    else:
        out = F.pad(
            initial.reshape(rows, width).T.contiguous(), (0, count - rows)
        ).contiguous()
    launch(
        _mma,
        lhs,
        weight.float().contiguous(),
        out,
        int(initial is not None),
        count,
        width,
        inner,
    )
    return out[:, :rows].T.contiguous().reshape(*x.shape[:-1], width)


def vector(x, weight):
    width, inner = weight.shape
    if x.numel() != inner:
        raise ValueError("Expected one input vector")
    matrix = weight.float().T.contiguous()
    if width % 128:
        matrix = F.pad(matrix, (0, (-width) % 128))
    out = matrix.new_empty(matrix.size(1))
    launch(_gemv, x.float().contiguous(), matrix, out, 0, 1, out.numel(), inner)
    return out[:width].reshape(*x.shape[:-1], width)


def lanes(x):
    return (
        x.reshape(-1, x.size(-1) // 64, 2, 32)
        .transpose(1, 2)
        .reshape(*x.shape[:-1], 2, -1)
        .unbind(-2)
    )


def linear(x, weight, decoding, parts):
    if not decoding:
        chunks = zip(x.chunk(parts, -1), weight.chunk(parts, -1))
        return (
            torch.stack([matmul(a, b) for a, b in chunks])
            .bfloat16()
            .float()
            .sum(0)
            .bfloat16()
        )
    if weight.shape == (1024, 3072):
        if x.shape != (1, 1, 3072):
            raise ValueError("Expected a single 3072-channel token")
        out = x.new_empty((1, 1, 1024), dtype=torch.float32)
        launch(_kv, x.float().contiguous(), weight.float().T.contiguous(), out)
        return out.bfloat16()
    if weight.size(1) == 3072:
        chunks = zip(lanes(x), lanes(weight))
    else:
        chunks = zip(x.chunk(4, -1), weight.chunk(4, -1))
    projected = torch.stack([vector(a, b) for a, b in chunks])
    return projected.cpu().sum(0).bfloat16().to(projected.device)
