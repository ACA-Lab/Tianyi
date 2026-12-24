"""Match PyTorch 2.6 reduction and rounding order for distilled LTX-2.3."""

from functools import wraps

import torch
from torch.nn import functional as F

rms_norm = F.rms_norm
conv3d = F.conv3d


def gemma_norm(x, weight, eps):
    # Gemma's 256- and 3840-wide rows use 32 lanes of four FP32 values.
    width = x.size(-1)
    chunks = x.square().reshape(-1, width // 128, 32, 4).unbind(1)
    total = chunks[0]
    for chunk in chunks[1:]:
        total = total + chunk
    a, b, c, d = total.unbind(-1)
    lanes = a + b + c + d
    while lanes.size(1) > 1:
        lanes = lanes[:, ::2] + lanes[:, 1::2]
    mean = (lanes * (1 / width)).view(*x.shape[:-1], 1)
    return x * torch.rsqrt(mean + eps) * weight


@wraps(rms_norm)
def normalize(input, normalized_shape, weight=None, eps=None):
    if (
        input.dtype == torch.bfloat16
        and weight is not None
        and weight.dtype == input.dtype
    ):
        # Round the normalized activations before applying the gain.
        return rms_norm(input, normalized_shape, None, eps) * weight
    return rms_norm(input, normalized_shape, weight, eps)


@wraps(conv3d)
def convolve(input, weight, bias=None, *args, **kwargs):
    if bias is None or input.dtype != torch.bfloat16:
        return conv3d(input, weight, bias, *args, **kwargs)
    output = conv3d(input, weight, None, *args, **kwargs)
    return output.add_(bias.view(-1, 1, 1, 1))
