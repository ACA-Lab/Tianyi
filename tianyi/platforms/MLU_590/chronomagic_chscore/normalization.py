"""FP32 normalization and activation order for CoTracker 2."""

import torch

from ..ernie_image_q4_k_m.arithmetic import exp2, reciprocal, rsqrt
from ..ernie_image_q4_k_m.tables import load


# Reduce 512 pixels per lane group. The final feature pyramid level has 768 pixels.
def instance(x, eps=1e-5):
    assert (
        x.device.type == "cpu"
        and x.dtype == torch.float32
        and x.size(-1) * x.size(-2) >= 512
    )
    if x.size(-1) * x.size(-2) % 512:
        return instance_768(x, eps)
    u = x.reshape(-1, x.size(-1) * x.size(-2) // 512, 512).transpose(0, 1)
    mean = torch.zeros_like(u[0])
    s = torch.zeros_like(mean)
    for i, z in enumerate(u, 1):
        delta = z - mean
        mean = mean + delta / torch.full_like(delta, i)
        s = torch.addcmul(s, delta, z - mean)
    n = len(u)
    while mean.shape[1] > 1:
        left, right = mean[:, ::2], mean[:, 1::2]
        a, b = s[:, ::2], s[:, 1::2]
        f = 1 / (2 * n)
        mean = torch.addcmul(right * n, left, torch.full_like(left, n)) * f
        d = (left - right).square() * n * n
        s = a + torch.addcmul(b, d, torch.full_like(b, f))
        n *= 2
    mean = (mean * n) * (1 / n)
    inv = rsqrt(s / torch.full_like(s, n) + eps)
    return (x - mean.reshape(*x.shape[:2], 1, 1)) * inv.reshape(*x.shape[:2], 1, 1)


def instance_768(x, eps):
    u = x.flatten(2).reshape(-1, x.size(2) * x.size(3))
    assert u.size(1) == 768
    m = u[:, :512].clone()
    v = torch.zeros_like(m)
    d = u[:, 512:] - m[:, :256]
    m[:, :256] += d / 2
    v[:, :256] = d * (u[:, 512:] - m[:, :256])
    n = torch.ones_like(m)
    n[:, :256] = 2
    while m.shape[1] > 1:
        left, right = m[:, ::2], m[:, 1::2]
        a, b = v[:, ::2], v[:, 1::2]
        p, q = n[:, ::2], n[:, 1::2]
        n = p + q
        f = n.reciprocal()
        m = torch.addcmul(right * q, left, p) * f
        v = a + torch.addcmul(b, (left - right).square() * p * q, f)
    m = (m * n) * n.reciprocal()
    return (x - m.reshape(*x.shape[:2], 1, 1)) * rsqrt(v / n + eps).reshape(
        *x.shape[:2], 1, 1
    )


# CoTracker normalizes 384 features as 96 groups of four.
def layer_norm(z, eps=1e-6):
    assert z.size(-1) == 384 and z.dtype == torch.float32
    x = z.cpu().contiguous().reshape(-1, 96, 4)
    m = torch.zeros_like(x[:, :, 0])
    v = m.clone()
    for i, u in enumerate(x.unbind(2), 1):
        d = u - m
        m = torch.addcmul(m, d, torch.full_like(d, 1 / i))
        v = torch.addcmul(v, d, u - m)
    n = torch.full_like(m, 4.0)
    for stride in (16, 8, 4, 2, 1, 2, 1):

        def split(z):
            z = torch.nn.functional.pad(z, (0, (-z.size(1)) % (2 * stride)))
            return z.reshape(len(x), -1, 2, stride).transpose(1, 2).flatten(2).unbind(1)

        left, right = split(m)
        u, w = split(v)
        a, b = split(n)
        d = right - left
        n = a + b
        f = b / n
        g = a / n
        m = torch.addcmul(left * g, right, f)
        v = torch.addcmul(u + w, d.square() * a, f)
    return ((x.flatten(1) - m) * rsqrt(v / n + eps)).view_as(z).to(z.device)


def group_norm(x, w, b):
    assert x.size(-1) == 128 and x.dtype == torch.float32
    u = x.cpu().reshape(-1, 4, 32)
    m = torch.zeros_like(u[:, 0])
    v = m.clone()
    for i, z in enumerate(u.unbind(1), 1):
        d = z - m
        m = m + d / i
        v = torch.addcmul(v, d, z - m)
    k = 4
    while m.size(-1) > 1:
        left, right = m.chunk(2, -1)
        a, c = v.chunk(2, -1)
        d = right - left
        m = torch.addcmul(left, d, torch.full_like(d, 0.5))
        v = a + c + d.square() * (k * 0.5)
        k *= 2
    h = (x.cpu().reshape(-1, 128) - m) * rsqrt(v / 128 + 1e-5)
    return torch.addcmul(b, h, w).reshape_as(x).to(x.device)


def constant(i):
    return torch.tensor(i if i < 2**31 else i - 2**32, dtype=torch.int32).view(
        torch.float32
    )


def gelu(x):
    assert (
        x.dtype == torch.float32 and x.device.type == "cpu" and torch.isfinite(x).all()
    )
    z = x * constant(0x3F3504F3)
    a = z.abs()
    p = a >= constant(0x3F8060FE)
    u = torch.where(p, a, z * z)
    right = torch.where(p, constant(0x38EB4C3A), constant(0x38B1E96A))
    for b, s in [
        (0xBAAE005B, 0xBA574D20),
        (0x3C09919F, 0x3BAAD5EA),
        (0xBD24D99A, 0xBCDC1BE7),
        (0x3E235519, 0x3DE718AF),
        (0x3F69B4F9, 0xBEC093AC),
        (0x3F210A14, 0x3E0375D3),
    ]:
        right = torch.addcmul(torch.where(p, constant(b), constant(s)), right, u)
    v = torch.where(p, -a, z)
    y = torch.addcmul(v, right, v)
    e = torch.where(p, (1 - exp2(y.clamp(max=0))).copysign(z), y)
    return x * 0.5 * (1 + e)


def tanh(z):
    assert (
        z.dtype == torch.float32 and z.device.type == "cpu" and torch.isfinite(z).all()
    )
    w = z.square()
    right = constant(0x3C80F082)
    for k in (0xBD563CAE, 0x3E085941, 0xBEAAA9ED, 0):
        right = torch.addcmul(constant(k if k < 2**31 else k - 2**32), right, w)
    small = torch.addcmul(z, right, z)
    a = z.abs()
    i = (a.clamp(max=10) * constant(0x4038AA3B) * 16777216).long()
    e = torch.ldexp(load("positive")[i & 0xFFFFFF], (i >> 24).int())
    b = 1 - 2 * reciprocal(e + 1)
    big = torch.where(a >= constant(0x41102CB4), 1.0, b).copysign(z)
    return torch.where(a < constant(0x3F19999A), small, big)


def gelu_tanh(x):
    z = torch.addcmul(x, x * x * x, constant(0x3D372713)) * constant(0x3F4C422A)
    return (0.5 * x) * (1 + tanh(z))
