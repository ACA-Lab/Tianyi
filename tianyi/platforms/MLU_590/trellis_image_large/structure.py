"""CPU reductions for the 16³ sparse structure grid in TRELLIS Image Large."""

import ctypes
from functools import lru_cache

import torch

from tianyi.platforms.MLU_590.ernie_image_q4_k_m.tables import load


@lru_cache
def kernels():
    lib = ctypes.CDLL("/opt/tianyi/trellis-image/structure.so")
    pointers = [ctypes.c_void_p] * 4
    lib.input_projection.argtypes = pointers
    lib.input_projection.restype = None
    lib.time_projection.argtypes = pointers + [ctypes.c_int]
    lib.time_projection.restype = None
    lib.silu.argtypes = pointers[:3]
    lib.silu.restype = ctypes.c_int
    lib.attention.argtypes = pointers + [ctypes.c_int] * 4
    lib.attention.restype = None
    return lib


def pointers(*tensors):
    for tensor in tensors:
        if (
            tensor.device.type != "cpu"
            or tensor.dtype != torch.float32
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                "TRELLIS structure kernels require contiguous CPU float32 tensors"
            )
        yield tensor.data_ptr()


def input_projection(layer, x):
    if (
        x.shape != (1, 4096, 8)
        or layer.weight.shape != (1024, 8)
        or layer.bias.shape != (1024,)
    ):
        raise ValueError(
            "Expected one 16³ grid with 8 input channels and 1024 output channels"
        )
    rows = x.cpu().contiguous()
    weight = layer.weight.T.contiguous().cpu()
    bias = layer.bias.cpu()
    out = torch.empty((1, 4096, 1024), dtype=torch.float32, device="cpu")
    kernels().input_projection(*pointers(out, rows, weight, bias))
    return out.to(x.device)


def time_projection(layer, x):
    width = x.shape[-1]
    if (
        width not in (256, 1024)
        or x.shape != (1, width)
        or layer.weight.shape != (1024, width)
        or layer.bias.shape != (1024,)
    ):
        raise ValueError("Unexpected timestep projection dimensions")
    weight = layer.weight.cpu()
    bias = layer.bias.cpu()
    out = torch.empty((1, 1024), dtype=torch.float32, device="cpu")
    kernels().time_projection(*pointers(x, weight, bias, out), width)
    return out


def time_embedding(embedder, t):
    freq = torch.exp(
        -9.210340371976184 * torch.arange(128, dtype=torch.float32, device="cpu") / 128
    )
    features = sincos(t.cpu()[:, None].float() * freq[None])
    x = time_projection(embedder.mlp[0], features)
    activated = torch.empty_like(x)
    if kernels().silu(*pointers(x, activated, load("positive"))):
        raise ValueError("Timestep outside the supported SiLU range")
    return time_projection(embedder.mlp[2], activated).to(t.device)


def attention(q, k, v):
    if (
        q.shape != (1, 16, 4096, 64)
        or k.shape != v.shape
        or k.shape not in ((1, 16, 1374, 64), (1, 16, 4096, 64))
    ):
        raise ValueError("Unexpected TRELLIS structure attention dimensions")
    n = k.shape[-2]
    stride = (n + 127) // 128 * 128
    query = q[0].cpu().float().contiguous()
    keys = torch.zeros((16, 64, stride), dtype=torch.float32, device="cpu")
    values = torch.zeros((16, stride, 64), dtype=torch.float32, device="cpu")
    keys[..., :n] = k[0].cpu().transpose(-1, -2)
    values[:, :n, :] = v[0].cpu()
    out = torch.empty_like(query)
    for head in range(16):
        kernels().attention(
            *pointers(query[head], keys[head], values[head], out[head]),
            4096,
            n,
            stride,
            6,
        )
    return out.unsqueeze(0).half().to(q.device)


def sincos(x):
    # Limited to angles in the model's diffusion schedule. Split the first
    # reduction term into exact products for integer quadrants below 1024.
    q = (x * 0.6366197466850281).round()
    r = (x - q * 1.5703125) - q * 0.0004837512969970703125
    r = torch.addcmul(r, q, torch.full_like(r, -7.549789415861596e-08))
    r = torch.addcmul(r, q, torch.full_like(r, -5.390302953474238e-15))
    s = r * r

    def poly(a, b):
        return torch.addcmul(torch.full_like(r, b), a, s)

    sin = poly(torch.full_like(r, -0.00019574658654164523), 0.00833270326256752)
    sin = poly(sin, -0.16666662693023682)
    sin = torch.addcmul(r, sin, s * r)
    cos = poly(torch.full_like(r, 2.4279579520225525e-05), -0.0013887860113754869)
    cos = poly(cos, 0.041666727513074875)
    cos = poly(cos, -0.4999999701976776)
    cos = poly(cos, 1.0)
    quadrant = q - 4 * (q * 0.25).floor()
    odd = (quadrant == 1) | (quadrant == 3)
    a = torch.where(odd, cos, sin)
    b = torch.where(odd, sin, cos)
    return torch.cat(
        [
            torch.where((quadrant == 1) | (quadrant == 2), -b, b),
            torch.where(quadrant >= 2, -a, a),
        ],
        -1,
    )
