"""Match the reduction order for transposed image tokens and contiguous rows."""

import torch
from torch.nn import functional as F

from .ops import offsets


def inverse_rms(mean):
    v = mean + 1e-6
    rounded = (1 / v.double().sqrt()).float()
    index = (v.view(torch.int32) - (127 << 23)) & 0xFFFFFF
    delta = offsets("rsqrt", v.device)[index.long()]
    return (rounded.view(torch.int32) + delta).view(torch.float32)


def row_mean(a):
    n = a.size(-1)
    x = F.pad(a.square(), (0, -n % 128)).reshape(-1, (n + 127) // 128, 32, 4)
    s = x[:, 0]
    for v in x.unbind(1)[1:]:
        s = s + v
    z = s[:, :, 0]
    for v in s.unbind(2)[1:]:
        z = z + v
    for _ in range(5):
        z = z[:, ::2] + z[:, 1::2]
    return z * (1 / n)


def transposed_mean(a):
    u = F.pad(a.square(), (0, 144)).reshape(-1, 5, 4, 27, 4)
    s = u[:, 0].clone()
    for i in range(1, 5):
        s += u[:, i]
    v = s[:, 0]
    for i in range(1, 4):
        v = v + s[:, i]
    c = (v[:, :, 0] + v[:, :, 2]) + (v[:, :, 1] + v[:, :, 3])
    t = c[:, :4].clone()
    for i in range(4, 27, 4):
        t[:, : min(4, 27 - i)] += c[:, i : i + 4]
    return ((t[:, 0] + t[:, 2]) + (t[:, 1] + t[:, 3])) * (1 / 2016)


def rms(x, weight, transposed=False):
    a = x.float().reshape(-1, 2016)
    mean = transposed_mean(a) if transposed else row_mean(a)
    inv = inverse_rms(mean.reshape(-1, 1))
    y = (a * inv * weight.float()).bfloat16().view_as(x)
    if transposed:
        return y.transpose(1, 2).contiguous().transpose(1, 2)
    return y


def qnorm(x, w):
    s = x.float().square().reshape(-1, 72)
    a = s[:, :32] + s[:, 32:64]
    a[:, :8] += s[:, 64:]
    for _ in range(5):
        a = a[:, ::2] + a[:, 1::2]

    inv = inverse_rms(a * (1 / 72))
    return (x.float() * inv.view(*x.shape[:-1], 1) * w.float()).bfloat16()
