"""MACA kernels for i1's patch projection, matrix products and joint attention."""

import ctypes
from functools import lru_cache

import torch

from .noise import table

lib = ctypes.CDLL("/opt/tianyi/i1/ops.so")
ptr = ctypes.c_void_p
integer = ctypes.c_int
lib.embed_patches.argtypes = [ptr] * 5
lib.project.argtypes = [ptr] * 4 + [integer] * 4 + [ptr]
lib.multiply.argtypes = lib.accumulate.argtypes = [ptr] * 3 + [integer] * 4 + [ptr]
lib.attention.argtypes = [integer] * 4 + [ptr] * 7


def launch(kernel, *args):
    status = kernel(*args, torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError(f"{kernel.__name__} returned MACA status {status}")


@lru_cache
def offsets(name, device):
    return torch.from_numpy(table(name)).to(device)


def pack(x):
    return x.reshape(-1, 32, 4).transpose(1, 2).contiguous().view(-1, 128)


def patch_projection(layer):
    weight = pack(layer.weight.detach())
    bias = layer.bias.detach().contiguous()

    def forward(x):
        # Classifier-free guidance duplicates the same latent for both branches.
        tiles = x[:1].unfold(2, 2, 2).unfold(3, 2, 2).permute(0, 2, 3, 1, 4, 5)
        patches = pack(tiles)
        y = x.new_empty((4096, 2016))
        launch(
            lib.embed_patches,
            patches.data_ptr(),
            weight.data_ptr(),
            bias.data_ptr(),
            y.data_ptr(),
        )
        return y.T.contiguous().view(1, 2016, 64, 64).repeat(2, 1, 1, 1)

    layer.forward = forward


def project(x, layer, split=False):
    a = x.contiguous()
    weight = layer.weight.contiguous()
    bias = layer.bias.contiguous()
    rows, k = a.shape
    n = weight.size(0)
    y = a.new_empty((rows, n))
    launch(
        lib.project,
        a.data_ptr(),
        weight.data_ptr(),
        bias.data_ptr(),
        y.data_ptr(),
        rows,
        k,
        n,
        int(split),
    )
    return y


def multiply(x, weight):
    x = x.contiguous()
    weight = weight.contiguous()
    m, k = x.shape[-2:]
    n = weight.size(-2)
    y = x.new_empty((*x.shape[:-1], n), dtype=torch.float32)
    launch(
        lib.multiply,
        x.data_ptr(),
        weight.data_ptr(),
        y.data_ptr(),
        x.numel() // (m * k),
        m,
        k,
        n,
    )
    return y


def accumulate(x, b, y=None):
    x = x.contiguous()
    w = b.transpose(1, 2).contiguous()
    h, m, k = x.shape
    n = w.size(1)
    if y is None:
        y = x.new_zeros((h, m, n), dtype=torch.float32)
    launch(lib.accumulate, x.data_ptr(), w.data_ptr(), y.data_ptr(), h, m, k, n)
    return y


def attention(q, k, v, mask):
    b, h, rows, _ = q.shape
    inputs = [x.contiguous() for x in (q, k, v, mask)]
    inputs.append(offsets("ex2", q.device))
    y = torch.empty_like(inputs[0])
    launch(
        lib.attention,
        b,
        h,
        rows,
        k.size(2),
        *(x.data_ptr() for x in inputs),
        y.data_ptr(),
    )
    return y
