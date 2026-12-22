"""Match the reduction order for PhotoMaker group and layer normalization."""

from functools import lru_cache, partial

import torch
import triton
import triton.language as tl

from .operators import tables


@lru_cache
def device_table():
    return tables()["rsqrt"].cuda()


@triton.jit
def inverse(v, LUT):
    bits = v.to(tl.int32, bitcast=True)
    idx = (bits - (127 << 23)) & 16777215
    delta = tl.load(LUT + idx).to(tl.int32)
    raw = (1.0 / tl.sqrt(v.to(tl.float64))).to(tl.float32)
    return (raw.to(tl.int32, bitcast=True) + delta).to(tl.float32, bitcast=True)


@triton.jit
def group_stats(x, stats, n, eps, LUT):
    i = tl.program_id(0)
    j = tl.arange(0, 512)
    m = tl.full((512,), 0.0, tl.float32)
    s = tl.full((512,), 0.0, tl.float32)
    for k in range(0, n // 512):
        y = tl.load(x + i * n + k * 512 + j).to(tl.float32)
        d = y - m
        m = m + tl.div_rn(d, (k + 1).to(tl.float32))
        s = tl.fma(d, y - m, s)
    ma, mb = tl.split(tl.permute(tl.reshape(m, (16, 2, 16)), (0, 2, 1)))
    sa, sb = tl.split(tl.permute(tl.reshape(s, (16, 2, 16)), (0, 2, 1)))
    delta = mb - ma
    m = ma + delta * 0.5
    s = sa + sb + delta * delta * ((n // 512) * 0.5)
    ma, mb = tl.split(tl.permute(tl.reshape(m, (16, 2, 8)), (0, 2, 1)))
    sa, sb = tl.split(tl.permute(tl.reshape(s, (16, 2, 8)), (0, 2, 1)))
    delta = mb - ma
    m = ma + delta * 0.5
    s = sa + sb + delta * delta * ((n // 512) * 1.0)
    ma, mb = tl.split(tl.permute(tl.reshape(m, (16, 2, 4)), (0, 2, 1)))
    sa, sb = tl.split(tl.permute(tl.reshape(s, (16, 2, 4)), (0, 2, 1)))
    delta = mb - ma
    m = ma + delta * 0.5
    s = sa + sb + delta * delta * ((n // 512) * 2.0)
    ma, mb = tl.split(tl.permute(tl.reshape(m, (16, 2, 2)), (0, 2, 1)))
    sa, sb = tl.split(tl.permute(tl.reshape(s, (16, 2, 2)), (0, 2, 1)))
    delta = mb - ma
    m = ma + delta * 0.5
    s = sa + sb + delta * delta * ((n // 512) * 4.0)
    ma, mb = tl.split(tl.permute(tl.reshape(m, (16, 2, 1)), (0, 2, 1)))
    sa, sb = tl.split(tl.permute(tl.reshape(s, (16, 2, 1)), (0, 2, 1)))
    delta = mb - ma
    m = ma + delta * 0.5
    s = sa + sb + delta * delta * ((n // 512) * 8.0)
    ma, mb = tl.split(tl.permute(tl.reshape(m, (1, 2, 8)), (0, 2, 1)))
    sa, sb = tl.split(tl.permute(tl.reshape(s, (1, 2, 8)), (0, 2, 1)))
    delta = mb - ma
    m = ma + delta * 0.5
    s = sa + sb + delta * delta * ((n // 512) * 16.0)
    ma, mb = tl.split(tl.permute(tl.reshape(m, (1, 2, 4)), (0, 2, 1)))
    sa, sb = tl.split(tl.permute(tl.reshape(s, (1, 2, 4)), (0, 2, 1)))
    delta = mb - ma
    m = ma + delta * 0.5
    s = sa + sb + delta * delta * ((n // 512) * 32.0)
    ma, mb = tl.split(tl.permute(tl.reshape(m, (1, 2, 2)), (0, 2, 1)))
    sa, sb = tl.split(tl.permute(tl.reshape(s, (1, 2, 2)), (0, 2, 1)))
    delta = mb - ma
    m = ma + delta * 0.5
    s = sa + sb + delta * delta * ((n // 512) * 64.0)
    ma, mb = tl.split(tl.permute(tl.reshape(m, (1, 2, 1)), (0, 2, 1)))
    sa, sb = tl.split(tl.permute(tl.reshape(s, (1, 2, 1)), (0, 2, 1)))
    delta = mb - ma
    m = ma + delta * 0.5
    s = sa + sb + delta * delta * ((n // 512) * 128.0)
    mean = tl.sum(tl.reshape(m, (1,)), 0)
    var = tl.div_rn(tl.sum(tl.reshape(s, (1,)), 0), n.to(tl.float32))
    tl.store(stats + 2 * i, mean)
    tl.store(stats + 2 * i + 1, inverse(var + eps, LUT))


@triton.jit
def affine(X, A, B, Y, spatial, total):
    i = tl.program_id(0) * 512 + tl.arange(0, 512)
    c = i // spatial
    x = tl.load(X + i, i < total, other=0.0).to(tl.float32)
    a = tl.load(A + c, i < total, other=0.0)
    b = tl.load(B + c, i < total, other=0.0)
    tl.store(Y + i, tl.fma(x, a, b), i < total)


def transform(x, w, b, g, eps):
    import struct

    import torch

    n = x.numel() // (len(x) * g)
    if n % 512:
        return torch.nn.functional.group_norm(x, g, w, b, eps)
    x = x.contiguous()
    stats = x.new_empty((len(x) * g, 2))
    group_stats[(len(x) * g,)](
        x,
        stats,
        n,
        struct.unpack("e", struct.pack("e", eps))[0],
        device_table(),
        num_warps=4,
    )
    mean, inv = stats.float().view(len(x), g, 1, 1, 2).unbind(-1)
    a = w.float().view(1, g, -1, 1) * inv
    z = b.float().view(1, g, -1, 1) - a * mean
    y = torch.empty_like(x)
    affine[(triton.cdiv(x.numel(), 512),)](
        x,
        a.contiguous(),
        z.contiguous(),
        y,
        x.size(2) * x.size(3),
        x.numel(),
        num_warps=4,
    )
    return y


@triton.jit
def norm(X, W, B, Y, eps, LUT, N: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, 128)
    m = tl.full((128,), 0.0, tl.float32)
    s = tl.full((128,), 0.0, tl.float32)
    c = tl.full((128,), 0.0, tl.float32)
    for j in tl.static_range(0, ((N + 511) // 512) * 4):
        off = (j // 4) * 512 + lane * 4 + j % 4
        t = tl.load(X + row * N + off, mask=off < N, other=0.0).to(tl.float32)
        d = t - m
        z = tl.fma(d, tl.full((128,), 1.0 / (j + 1), tl.float32), m)
        s = tl.where(off < N, tl.fma(d, t - z, s), s)
        m = tl.where(off < N, z, m)
        c = c + (off < N).to(tl.float32)
    ma, mb = tl.split(tl.permute(tl.reshape(m, (4, 2, 16)), (0, 2, 1)))
    sa, sb = tl.split(tl.permute(tl.reshape(s, (4, 2, 16)), (0, 2, 1)))
    ca, cb = tl.split(tl.permute(tl.reshape(c, (4, 2, 16)), (0, 2, 1)))
    delta = mb - ma
    c = ca + cb
    t = tl.div_rn(1.0, c)
    g = ca * t
    f = cb * t
    m = tl.fma(mb, f, ma * g)
    s = (
        tl.fma(delta * delta, ca * f, sa + sb)
        if N == 640 or N == 768
        else tl.fma(delta * delta * cb, g, sa + sb)
    )
    ma, mb = tl.split(tl.permute(tl.reshape(m, (4, 2, 8)), (0, 2, 1)))
    sa, sb = tl.split(tl.permute(tl.reshape(s, (4, 2, 8)), (0, 2, 1)))
    ca, cb = tl.split(tl.permute(tl.reshape(c, (4, 2, 8)), (0, 2, 1)))
    delta = mb - ma
    c = ca + cb
    t = tl.div_rn(1.0, c)
    g = ca * t
    f = cb * t
    m = tl.fma(mb, f, ma * g)
    s = (
        tl.fma(delta * delta, ca * f, sa + sb)
        if N == 640 or N == 768
        else tl.fma(delta * delta * cb, g, sa + sb)
    )
    ma, mb = tl.split(tl.permute(tl.reshape(m, (4, 2, 4)), (0, 2, 1)))
    sa, sb = tl.split(tl.permute(tl.reshape(s, (4, 2, 4)), (0, 2, 1)))
    ca, cb = tl.split(tl.permute(tl.reshape(c, (4, 2, 4)), (0, 2, 1)))
    delta = mb - ma
    c = ca + cb
    t = tl.div_rn(1.0, c)
    g = ca * t
    f = cb * t
    m = tl.fma(mb, f, ma * g)
    s = (
        tl.fma(delta * delta, ca * f, sa + sb)
        if N == 640 or N == 768
        else tl.fma(delta * delta * cb, g, sa + sb)
    )
    ma, mb = tl.split(tl.permute(tl.reshape(m, (4, 2, 2)), (0, 2, 1)))
    sa, sb = tl.split(tl.permute(tl.reshape(s, (4, 2, 2)), (0, 2, 1)))
    ca, cb = tl.split(tl.permute(tl.reshape(c, (4, 2, 2)), (0, 2, 1)))
    delta = mb - ma
    c = ca + cb
    t = tl.div_rn(1.0, c)
    g = ca * t
    f = cb * t
    m = tl.fma(mb, f, ma * g)
    s = (
        tl.fma(delta * delta, ca * f, sa + sb)
        if N == 640 or N == 768
        else tl.fma(delta * delta * cb, g, sa + sb)
    )
    ma, mb = tl.split(tl.permute(tl.reshape(m, (4, 2, 1)), (0, 2, 1)))
    sa, sb = tl.split(tl.permute(tl.reshape(s, (4, 2, 1)), (0, 2, 1)))
    ca, cb = tl.split(tl.permute(tl.reshape(c, (4, 2, 1)), (0, 2, 1)))
    delta = mb - ma
    c = ca + cb
    t = tl.div_rn(1.0, c)
    g = ca * t
    f = cb * t
    m = tl.fma(mb, f, ma * g)
    s = (
        tl.fma(delta * delta, ca * f, sa + sb)
        if N == 640 or N == 768
        else tl.fma(delta * delta * cb, g, sa + sb)
    )
    ma, mb = tl.split(tl.permute(tl.reshape(m, (1, 2, 2)), (0, 2, 1)))
    sa, sb = tl.split(tl.permute(tl.reshape(s, (1, 2, 2)), (0, 2, 1)))
    ca, cb = tl.split(tl.permute(tl.reshape(c, (1, 2, 2)), (0, 2, 1)))
    delta = mb - ma
    c = ca + cb
    t = tl.div_rn(1.0, c)
    g = ca * t
    f = cb * t
    m = tl.fma(mb, f, ma * g)
    s = (
        tl.fma(delta * delta, ca * f, sa + sb)
        if N == 640 or N == 768
        else tl.fma(delta * delta * cb, g, sa + sb)
    )
    ma, mb = tl.split(tl.permute(tl.reshape(m, (1, 2, 1)), (0, 2, 1)))
    sa, sb = tl.split(tl.permute(tl.reshape(s, (1, 2, 1)), (0, 2, 1)))
    ca, cb = tl.split(tl.permute(tl.reshape(c, (1, 2, 1)), (0, 2, 1)))
    delta = mb - ma
    c = ca + cb
    t = tl.div_rn(1.0, c)
    g = ca * t
    f = cb * t
    m = tl.fma(mb, f, ma * g)
    s = (
        tl.fma(delta * delta, ca * f, sa + sb)
        if N == 640 or N == 768
        else tl.fma(delta * delta * cb, g, sa + sb)
    )
    mean = tl.sum(tl.reshape(m, (1,)), 0)
    inv = inverse(tl.div_rn(tl.sum(tl.reshape(s, (1,)), 0), 1.0 * N) + eps, LUT)
    for j in tl.static_range(0, (N + 127) // 128):
        off = j * 128 + lane
        x = tl.load(X + row * N + off).to(tl.float32)
        w = tl.load(W + off).to(tl.float32)
        b = tl.load(B + off).to(tl.float32)
        tl.store(Y + row * N + off, tl.fma((x - mean) * inv, w, b))


def apply(x, w, b, e):
    import torch

    n = x.size(-1)
    x = x.contiguous()
    out = torch.empty_like(x)
    norm[(x.numel() // n,)](x, w, b, out, e, device_table(), N=n, num_warps=2)
    return out


def install(pipe):
    for layer in pipe.unet.modules():
        if isinstance(layer, torch.nn.GroupNorm):
            layer.forward = partial(
                transform,
                w=layer.weight,
                b=layer.bias,
                g=layer.num_groups,
                eps=layer.eps,
            )
    for model in (pipe.text_encoder, pipe.text_encoder_2, pipe.id_encoder, pipe.unet):
        for layer in model.modules():
            if type(layer) is torch.nn.LayerNorm and layer.normalized_shape[0] in (
                640,
                768,
                1024,
                1280,
                2048,
                4096,
            ):
                layer.forward = partial(
                    apply, w=layer.weight, b=layer.bias, e=layer.eps
                )
