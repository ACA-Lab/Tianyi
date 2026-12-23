"""Reproduce the BF16 projections and four-way reductions of StepVideo T2V."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from tianyi.platforms.MUXI_C500._matmul import matmul
from tianyi.platforms.MUXI_C500.ctm_lsun_bedroom.rounding import rsqrt

FREQUENCIES = (
    Path(__file__).resolve().parents[1] / "ltx23_soft_enhance/frequencies.json"
)


def timestep(layer, args, output):
    freq = torch.tensor(json.loads(FREQUENCIES.read_text()), device="cpu")
    phase = args[0].float().cpu()[:, None] * freq
    return torch.cat((phase.cos(), phase.sin()), dim=1).to(output)


def linear(layer, args, output):
    x = args[0].cpu()
    weight = layer.weight.cpu()
    y = matmul(x.reshape(-1, x.size(-1)), weight.T) + layer.bias.cpu().float()
    return y.reshape_as(output).to(output)


def patch_embedding(layer, args, output):
    x = args[0].cpu().movedim(1, -1)
    y = matmul(x.reshape(-1, x.size(-1)), layer.weight.cpu().flatten(1).T)
    y = y.bfloat16() + layer.bias.cpu()
    return y.view(*x.shape[:-1], -1).movedim(-1, 1).contiguous().to(output)


def inverse_root(x):
    return torch.from_numpy(rsqrt(x.contiguous().numpy()))


def normalize(x, layer):
    # Merge the same 128 Welford partials as the A100 layer norm.
    groups = x.float().reshape(len(x), 12, 128, 4).transpose(2, 3).flatten(1, 2)
    mean = groups[:, 0]
    squares = torch.zeros_like(mean)
    for i, value in enumerate(groups.unbind(1)[1:], 2):
        delta = value - mean
        mean = torch.addcmul(mean, delta, delta.new_tensor(1 / i))
        squares = torch.addcmul(squares, delta, value - mean)
    mean = mean.view(len(x), 4, 32)
    squares = squares.view(len(x), 4, 32)
    count = 48
    while count < x.size(-1):
        if mean.size(-1) == 1:
            mean, squares = mean.flatten(1), squares.flatten(1)
        left, right = mean.chunk(2, -1)
        a, b = squares.chunk(2, -1)
        mean = (left + right) * 0.5
        squares = a + b + (right - left).square() * count * 0.5
        count *= 2
    inv = inverse_root(squares.reshape(-1, 1) / count + layer.eps)
    z = (x.float() - mean.reshape(-1, 1)) * inv
    return torch.addcmul(
        layer.bias.cpu().float(), z, layer.weight.cpu().float()
    ).bfloat16()


def layer_norm(layer, args, output):
    rows = args[0].cpu().reshape(-1, layer.weight.numel())
    result = torch.cat([normalize(part, layer) for part in rows.split(512)])
    return torch.empty_like(output).copy_(result.view_as(output))


def head_norm(layer, args, output):
    weight = layer.weight.cpu()
    for rows, dest in zip(args[0].split(768, 1), output.split(768, 1), strict=True):
        x = rows.cpu().float()
        total = sum(x.square().reshape(-1, 4, 32).unbind(1))
        while total.size(1) > 1:
            total = total[:, ::2] + total[:, 1::2]
        inv = inverse_root(total / x.size(-1) + layer.eps)
        dest.copy_((x * inv.view(*x.shape[:-1], 1)).bfloat16() * weight)
    return output


def project(x, w):
    rows = x.reshape(-1, x.size(-1)).cpu()
    y = torch.empty((len(rows), len(w)), dtype=x.dtype, device="cpu")
    for cols, dest in zip(w.cpu().split(64), y.split(64, 1), strict=True):
        dest.copy_(matmul(rows, cols.T))
    return y.view(*x.shape[:-1], len(w))


def projection(layer, args, output):
    return project(args[0], layer.weight).to(output)


def text_projection(layer, args, output):
    x = args[0].cpu()
    w = layer.weight.cpu()
    rows = x.reshape(-1, x.size(-1))
    if layer.bias is not None and x.size(-1) == 6144:
        a, b = rows.chunk(2, -1)
        left, right = w.chunk(2, 1)
        y = matmul(a, left.T).bfloat16().float() + matmul(b, right.T)
    else:
        y = matmul(rows, w.T)
    if layer.bias is not None:
        y += layer.bias.cpu().float()
    return y.reshape_as(output).to(output)


def ring_sum(layer, args, output, *, host):
    # Each of the 24 A100 communication channels reduces eight segments.
    # The starting rank rotates within the four tensor-parallel shards.
    parts = []
    for x, w in zip(args[0].chunk(4, -1), layer.weight.chunk(4, 1), strict=True):
        y = project(x, w) if host else F.linear(x.contiguous(), w.contiguous())
        parts.append(y.flatten())
    result = torch.empty_like(parts[0])
    start = 0
    for _ in range(24):
        for i, size in enumerate((1048576,) * 4 + (571392,) * 3 + (567296,)):
            stop = start + size
            dest = result[start:stop]
            dest.copy_(parts[(i + 1) % 4][start:stop])
            for j in (2, 3, 4):
                dest.add_(parts[(i + j) % 4][start:stop])
            start = stop
    return output.copy_(result.reshape_as(output))
