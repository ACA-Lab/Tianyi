"""BF16 online attention for the T5Gemma and i1 text paths."""

import math
from functools import lru_cache

import torch
from torch.nn import functional as F

from .norm import inverse_rms, qnorm, rms, row_mean
from .ops import accumulate, multiply, offsets, project


def denominator(p, den):
    x = p.reshape(*p.shape[:-1], 4, 4, 4, 2).transpose(-1, -2).flatten(-3, -2)
    z = x[..., 0, :]
    for a in x.unbind(-2)[1:]:
        z = z + a
    a, b, c, d = z.unbind(-1)
    for u in ((a + b) + (c + d)).split(1, -1):
        den = u if den is None else den + u
    return den


def exp(t):
    i = (-t).clamp(2**-26, 125).view(torch.int32) - (101 << 23)
    delta = offsets("ex2", t.device)[i.long()]
    return (
        torch.exp2(t.double()).float().view(torch.int32)
        + torch.where((t <= -(2**-26)) & (t >= -125), delta, 0)
    ).view(torch.float32)


def linear(x, w):
    if w.shape == (1024, 2304):
        a = w.reshape(1024, -1, 2, 32)
        b = x.reshape(len(x), -1, 2, 32)
        return sum(
            multiply(b[:, :, i].flatten(1), a[:, :, i].flatten(1)) for i in range(2)
        ).bfloat16()
    if w.shape == (2304, 9216):
        return sum(
            multiply(a, b).bfloat16().float()
            for a, b in zip(x.chunk(3, -1), w.chunk(3, -1))
        ).bfloat16()
    return multiply(x, w).bfloat16()


def sdpa(q, k, v):
    n = k.size(1)
    d = multiply(q, F.pad(k, (0, 0, 0, 128 - n))) * 0.0625
    d[..., n:] = -torch.inf
    s = math.log2(math.e)
    t = d * s - d.amax(-1, True) * s

    p = exp(t)
    den = denominator(p, None)
    y = multiply(p.bfloat16(), F.pad(v, (0, 0, 0, 128 - n)).transpose(1, 2))
    return (y * den.reciprocal()).bfloat16()


def norm(x, w):
    a = x.float()
    return (a * inverse_rms(row_mean(a)) * (1 + w.float())).bfloat16()


def install_encoder(encoder):
    def bind(layer, op):
        def forward(x):
            return op(x[0], layer.weight).unsqueeze(0)

        layer.forward = forward

    for layer in encoder.modules():
        if isinstance(layer, torch.nn.Linear):
            bind(layer, linear)
        elif type(layer).__name__ == "T5GemmaRMSNorm":
            bind(layer, norm)
    original = encoder.forward

    def encode(*args, **kwargs):
        length = int(kwargs["attention_mask"].sum())
        native = F.scaled_dot_product_attention
        if length > 128:
            return original(*args, **kwargs)

        def attention(q, k, v, **options):
            return sdpa(q[0], k[0, :, :length], v[0, :, :length]).unsqueeze(0)

        F.scaled_dot_product_attention = attention
        try:
            return original(*args, **kwargs)
        finally:
            F.scaled_dot_product_attention = native

    encoder.forward = encode


@lru_cache(None)
def silu_table(dev):
    return F.silu(
        torch.arange(65536, device="cpu", dtype=torch.int32)
        .to(torch.int16)
        .view(torch.bfloat16)
    ).to(dev)


def silu(x):
    return silu_table(x.device)[x.view(torch.int16).long() & 65535]


def adapter_attention(q, k, v, bs=64):
    h, n, w = q.shape
    t = accumulate(q, k.transpose(1, 2))
    s = math.log2(math.e) / math.sqrt(w)
    prev = den = y = None
    for i in reversed(range(0, n, bs)):
        a = t[:, :, i : i + bs]
        mx = a.amax(-1, True)
        if prev is not None:
            mx = torch.maximum(prev, mx)
            r = exp((prev - mx) * s)
        p = exp(a * s - mx * s)
        u = p.view(h, n, -1, 4, 2)
        acc = u[:, :, 0, :, 0]
        if prev is not None:
            acc = (den.double() * r.double() + acc.double()).float()
        for j in range(1, bs // 4):
            acc = acc + u[:, :, j // 2, :, j % 2]
        den = acc
        prev = mx
        y = accumulate(
            p.bfloat16(),
            torch.nn.functional.pad(v[:, i : i + bs], (0, 8)),
            None if i + bs == n else (y * r).contiguous(),
        )
    a, b, c, d = den.unbind(-1)
    return (y[:, :, :w] * ((a + c) + (b + d)).unsqueeze(-1).reciprocal()).bfloat16()


def adapter(a, t):
    def lin(m, x):
        return project(x.flatten(0, 1), m, False).view(2, 256, -1)

    def normalize(m, x):
        return rms(x, m.scale, False)

    def attention(m, x):
        q, k, v = [
            z.transpose(1, 2)
            for z in lin(m.qkv, x).reshape(2, 256, 3, 28, 72).unbind(2)
        ]
        q = qnorm(q, m.q_norm.scale)
        k = qnorm(k, m.k_norm.scale)
        y = adapter_attention(*(u.flatten(0, 1) for u in (q, k, v)), bs=64)
        return lin(m.proj, y.view(2, 28, 256, 72).transpose(1, 2).reshape(2, 256, -1))

    x = lin(a.connector_in, t)
    for m, n, p, b in [
        (a.connector_norm1, a.connector_attn, a.connector_norm2, a.connector_mlp),
        (a.connector_norm3, a.connector_attn2, a.connector_norm4, a.connector_mlp2),
    ]:
        x = x + attention(n, normalize(m, x))
        f, g = lin(b.w12, normalize(p, x)).chunk(2, -1)
        x = x + lin(b.w3, silu(f) * g)
    return x
