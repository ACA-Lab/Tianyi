"""Numerics for the Misto ControlNet sampler and ComfyUI FLUX backbone."""

import math
from contextlib import ExitStack
from functools import partial, wraps
from unittest.mock import patch

import torch

from tianyi.platforms.MLU_590.a100_noise import normal_noise


def get_noise(num_samples, height, width, device, dtype, seed):
    shape = (num_samples, 16, 2 * math.ceil(height / 16), 2 * math.ceil(width / 16))
    values, _ = normal_noise(seed, math.prod(shape))
    return torch.from_numpy(values).reshape(shape).to(dtype).to(device)


def attention(q, k, v):
    # Limit the FP32 attention matrix to 512 query rows at a time.
    with torch.autocast(device_type=q.device.type, enabled=False):
        keys = k.float().transpose(-2, -1)
        values = v.float()
        result = torch.empty_like(q)
        scale = q.size(-1) ** -0.5
        for start in range(0, q.size(2), 512):
            rows = slice(start, start + 512)
            scores = (q[:, :, rows].float() @ keys) * scale
            result[:, :, rows] = (scores.softmax(dim=-1) @ values).to(q.dtype)
    return result


def rms_norm(layer, x):
    # PyTorch 2.6 rounds the normalized input before multiplying by the weight.
    eps = (
        torch.finfo(x.dtype).eps
        if layer.eps is None
        else float(torch.tensor(layer.eps, dtype=x.dtype, device="cpu"))
    )
    values = x.float()
    inv = torch.rsqrt(values.pow(2).mean(-1, keepdim=True).add_(eps))
    return (values * inv).type_as(x) * layer.weight


def normalize_backbone(denoise):
    @wraps(denoise)
    def run(*, model, **kwargs):
        # Leave the publisher's separate ControlNet normalization intact.
        with ExitStack() as stack:
            for name, layer in model.named_modules():
                if name.endswith((".query_norm", ".key_norm")):
                    stack.enter_context(
                        patch.object(layer, "forward", partial(rms_norm, layer))
                    )
            return denoise(model=model, **kwargs)

    return run
