"""Reproduce the FP32 reduction order of AiM's VQ decoder on the host."""

from types import MethodType

import numpy as np
import torch
from models.stage1 import vq_model

from .convolution import convolution

exp_offsets = np.load("/assets/aim-exp.npy", mmap_mode="r").reshape(-1)
rsqrt_offsets = np.load("/assets/aim-rsqrt.npy", mmap_mode="r")


def exp(x):
    value = np.exp(x.astype(np.float64)).astype(np.float32)
    bits = x.view(np.uint32)
    index = ((bits - (102 << 23)) & 0x0FFFFFFF) | ((bits >> 31) << 28)
    inside = (np.abs(x) < 80) & (np.abs(x) >= 2**-25)
    value.view(np.int32)[:] += np.where(inside, exp_offsets[index], np.int8(0))
    return value


def silu(x):
    flat = x.detach().cpu().contiguous().numpy().reshape(-1)
    result = np.empty_like(flat)
    for start in range(0, flat.size, 1 << 20):
        chunk = flat[start : start + (1 << 20)]
        result[start : start + chunk.size] = chunk * (
            np.float32(1) / (np.float32(1) + exp(-chunk))
        )
    return torch.from_numpy(result.reshape(x.shape)).to(x.device)


def fma(a, b, c):
    return (a.astype(np.float64) * b + c).astype(np.float32)


def group_norm(layer, x):
    groups = x.size(0) * layer.num_groups
    values = x.detach().cpu().numpy().reshape(groups, -1)
    # Each lane accumulates Welford statistics before two tree reductions.
    means = np.zeros((groups, 512), dtype=np.float32)
    sums = np.zeros_like(means)
    for count, row in enumerate(values.reshape(groups, -1, 512).transpose(1, 0, 2), 1):
        delta = row - means
        means = means + delta / count
        sums = fma(delta, row - means, sums)
    for width in (32, 16):
        means = means.reshape(groups, -1, width)
        sums = sums.reshape(means.shape)
        while width > 1:
            width //= 2
            delta = means[..., width:] - means[..., :width]
            sums = (
                sums[..., :width]
                + sums[..., width:]
                + delta * delta * np.float32(count * 0.5)
            )
            means = means[..., :width] + delta * np.float32(0.5)
            count *= 2
    variance = sums / np.float32(count) + np.float32(layer.eps)
    inverse = (1 / np.sqrt(variance.astype(np.float64))).astype(np.float32)
    inverse.view(np.int32)[:] += rsqrt_offsets[
        (variance.view(np.int32) - (127 << 23)) & 0xFFFFFF
    ]
    weights = layer.weight.detach().cpu().numpy().reshape(groups, -1)
    bias = layer.bias.detach().cpu().numpy().reshape(groups, -1)
    scale = weights * inverse.reshape(groups, 1)
    offset = bias - scale * means.reshape(groups, 1)
    y = fma(
        values.reshape(groups, scale.shape[1], -1),
        scale[:, :, None],
        offset[:, :, None],
    )
    return torch.from_numpy(y.reshape(x.shape)).to(x.device)


def matmul(a, b):
    out = np.zeros((a.shape[0], b.shape[1]), dtype=np.float32)
    for i in range(a.shape[1]):
        out = fma(a[:, i : i + 1], b[i], out)
    return out


def project(layer, x):
    weight = layer.weight.detach().cpu().numpy()[:, :, 0, 0]
    y = matmul(weight, x.detach().cpu().numpy().reshape(8, -1))
    y += layer.bias.detach().cpu().numpy()[:, None]
    return torch.from_numpy(y.reshape(1, 256, 16, 16)).to(x.device)


def attention(layer, x):
    h = layer.norm(x)
    q, k, v = [
        p(h).detach().cpu().contiguous().numpy().reshape(512, 256)
        for p in (layer.q, layer.k, layer.v)
    ]
    logits = np.zeros((256, 256), dtype=np.float32)
    for start in range(0, 512, 64):
        parts = []
        for i in range(start, start + 32, 8):
            rows = np.r_[i : i + 8, i + 32 : i + 40]
            parts.append(matmul(q[rows].T, k[rows]))
        logits += (parts[0] + parts[1]) + (parts[2] + parts[3])
    logits *= np.float32(512**-0.5)
    weights = exp(logits - logits.max(-1, keepdims=True))
    total = sum(weights.reshape(256, 8, 32).transpose(1, 0, 2))
    for width in (16, 8, 4, 2, 1):
        total = total[:, :width] + total[:, width:]
    weights /= total
    output = sum(
        matmul(v[:, i : i + 64], weights[:, i : i + 64].T) for i in range(0, 256, 64)
    )
    return x + layer.proj_out(torch.from_numpy(output).reshape_as(x).to(x.device))


def install(vqvae):
    vq_model.nonlinearity = silu
    vqvae.post_quant_conv.forward = MethodType(project, vqvae.post_quant_conv)
    operations = {
        torch.nn.Conv2d: convolution,
        torch.nn.GroupNorm: group_norm,
        vq_model.AttnBlock: attention,
    }
    for layer in vqvae.decoder.modules():
        if type(layer) in operations:
            layer.forward = MethodType(operations[type(layer)], layer)
