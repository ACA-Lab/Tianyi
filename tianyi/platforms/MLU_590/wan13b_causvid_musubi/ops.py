"""CPU reductions used by the BF16 Wan transformer and UMT5."""

import ctypes
import math
from functools import lru_cache

import torch

from .tables import load_table


@lru_cache(maxsize=1)
def kernels():
    lib = ctypes.CDLL("/opt/tianyi/wan_causvid.so")
    sizes = [ctypes.c_int] * 3
    buffers = [ctypes.c_void_p] * 3
    lib.project.argtypes = sizes + buffers
    lib.text_mm.argtypes = buffers + sizes
    lib.project.restype = lib.text_mm.restype = None
    return lib


def project(x, weights, out=None):
    x = x.float().contiguous()
    weights = weights.float().contiguous()
    rows, inner = x.shape
    width = weights.size(1)
    if out is None:
        out = torch.zeros(rows, width)
    if (
        weights.size(0) != inner
        or inner % 8
        or width % 8
        or out.shape != (rows, width)
        or out.dtype != torch.float32
        or not out.is_contiguous()
        or any(t.device.type != "cpu" for t in (x, weights, out))
    ):
        raise ValueError(
            "Expected CPU matrices with inner and output dimensions divisible by eight"
        )
    kernels().project(
        inner, width, rows, x.data_ptr(), weights.data_ptr(), out.data_ptr()
    )
    return out


@lru_cache(maxsize=4)
def table(name):
    return load_table(name, torch.bfloat16 if name == "gelu" else torch.float32)


def exp2(x):
    # The subtraction of rounded attention logits can leave small positive values.
    pos = (x.clamp_min(0) * (1 << 23)).long()
    bits = (-x.clamp(-126, 0) * (1 << 24)).long()
    values = torch.ldexp(table("exp2")[bits & 0xFFFFFF], -(bits >> 24).int())
    return torch.where(x > 0, table("positive")[pos], values.masked_fill(x < -126, 0))


def rsqrt(x):
    bits = x.contiguous().view(torch.int32)
    exponent = ((bits >> 23) - 127) // 2
    index = bits - ((127 + 2 * exponent) << 23)
    return torch.ldexp(table("rsqrt")[index.long()], -exponent)


def fuse(a, b, c):
    return (a.double() * b + c).float()


def combine(stats):
    while stats[0].size(-1) > 1:
        (mean, other), (var, other_var), (count, other_count) = [
            v.chunk(2, -1) for v in stats
        ]
        total = count + other_count
        denom = total.clamp_min(1)
        ratio = other_count / denom
        stats = (
            fuse(ratio, other, (count / denom) * mean),
            fuse((other - mean).square() * count, ratio, var + other_var),
            total,
        )
    return stats


def layer_norm(layer, hidden):
    # Welford reduction with 128 lanes per row and four values per lane.
    x = hidden[0].cpu().float()
    mean = torch.zeros(len(x), 128)
    var = torch.zeros_like(mean)
    for count, values in enumerate(
        x.reshape(len(x), 3, 128, 4).transpose(2, 3).flatten(1, 2).unbind(1), 1
    ):
        delta = values - mean
        mean = fuse(delta, torch.tensor(1 / count, dtype=torch.float32), mean)
        var = fuse(delta, values - mean, var)
    stats = combine(
        [v.view(len(x), 4, 32) for v in (mean, var, torch.full_like(mean, count))]
    )
    mean, var, count = combine([v.flatten(1) for v in stats])
    out = (x - mean) * rsqrt(var / count + layer.eps)
    if layer.weight is not None:
        out = fuse(out, layer.weight.cpu().float(), layer.bias.cpu().float())
    return out[None].to(hidden.device)


def qk_norm(layer, hidden):
    x = hidden.cpu().float()
    squares = x.square().reshape(-1, 12, 32, 4)
    total = sum(sum(squares.unbind(1)).unbind(-1))
    while total.size(-1) > 1:
        total = total[:, ::2] + total[:, 1::2]
    eps = float(torch.tensor(layer.eps, dtype=hidden.dtype))
    normalized = (x * rsqrt(total * (1 / 1536) + eps)).bfloat16()
    return (normalized * layer.weight.cpu()).to(hidden.device)


def attention_head(query, key, value):
    scale = torch.tensor(1 / math.sqrt(128)) * torch.tensor(math.log2(math.e))
    logits = project(query, key.T)
    rows = len(query)
    out = torch.zeros(rows, 128)
    denom = torch.zeros(rows, 4)
    maximum = torch.full((rows, 1), -torch.inf)
    for start in range(len(key) - 64, -1, -64):
        tile = logits[:, start : start + 64]
        previous = maximum
        maximum = torch.maximum(maximum, tile.amax(-1, keepdim=True))
        alpha = exp2((previous - maximum) * scale)
        weights = exp2(tile * scale - maximum * scale)
        out = project(weights.bfloat16(), value[start : start + 64], out * alpha)
        parts = weights.view(rows, -1, 4, 2).transpose(1, 2).flatten(-2).unbind(-1)
        denom = torch.addcmul(parts[0], denom, alpha)
        for part in parts[1:]:
            denom = denom + part
    sums = (denom[:, 0] + denom[:, 2]) + (denom[:, 1] + denom[:, 3])
    return (out * (1 / sums[:, None])).bfloat16()


def attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
    if (
        attn_mask is not None
        or dropout_p
        or is_causal
        or q.shape != (1, 1280, 12, 128)
        or k.shape != v.shape
        or k.shape[1] not in (512, 1280)
    ):
        raise ValueError(
            "Expected unmasked Wan attention for a 17-frame 256 x 256 clip"
        )
    heads = [tensor.cpu()[0].unbind(1) for tensor in (q, k, v)]
    return torch.stack([attention_head(*inputs) for inputs in zip(*heads)], 1)[None].to(
        q.device
    )
