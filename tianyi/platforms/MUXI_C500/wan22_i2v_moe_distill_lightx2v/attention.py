"""Accumulate the Wan VAE spatial attention in 128-key tiles."""

import math

import numpy as np
import torch

from tianyi.platforms.MUXI_C500._matmul import matmul
from tianyi.platforms.MUXI_C500.ctm_lsun_bedroom.rounding import adjust

from .convolution import pointwise, rms


def exp2(x):
    values = x.contiguous().numpy()
    result = np.exp2(values.astype(np.float64)).astype(np.float32)
    adjust(result, values, "ex2", -26, (values <= -(2**-26)) & (values >= -125))
    return torch.from_numpy(result)


def accumulate(q, k, v):
    scores = matmul(q, k.T) * (q.size(1) ** -0.5)
    log2e = math.log2(math.e)
    peak = None
    output = None
    total = 0
    for start in range(0, len(k), 128):
        tile = scores[:, start : start + 128]
        high = tile.amax(1, keepdim=True)
        if peak is not None:
            high = torch.maximum(high, peak)
            scale = exp2(peak * log2e - high * log2e)
            total = total * scale
        weights = exp2(tile * log2e - high * log2e)
        product = matmul(weights.bfloat16(), v[start : start + 128])
        lanes = weights.reshape(len(q), -1, 4, 4, 2).transpose(2, 3).flatten(3)
        subtotal = lanes[..., 0]
        for part in lanes.unbind(-1)[1:]:
            subtotal = subtotal + part
        a, b, c, d = subtotal.unbind(-1)
        for part in ((a + b) + (c + d)).split(1, 1):
            total = total + part
        if start + 128 >= len(k):
            inv = 1.0 / total
            if peak is None:
                return (product * inv).bfloat16()
            return torch.addcmul(output * (scale * inv), product, inv).bfloat16()
        output = product if peak is None else torch.addcmul(product, output, scale)
        peak = high


def attention(layer, x):
    image = x[0, :, 0].cpu()
    z = rms(image, layer.norm.gamma.cpu())
    q, k, v = pointwise(z, layer.to_qkv).flatten(1).T.chunk(3, 1)
    y = torch.cat([accumulate(rows, k, v) for rows in q.split(768)])
    return x + pointwise(y.T.reshape_as(image), layer.proj)[None, :, None].to(x)
