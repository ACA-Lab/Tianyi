"""Match PyTorch 2.6 BF16 rounding in LTX query and key normalization."""

from functools import wraps

import torch
from torch.nn import functional as F


def install_bf16_rms_norm():
    original = F.rms_norm

    @wraps(original)
    def rms_norm(input, normalized_shape, weight=None, eps=None):
        if (
            input.device.type == "mlu"
            and input.dtype == torch.bfloat16
            and weight is not None
            and weight.dtype == input.dtype
            and eps == 1e-5
            and tuple(normalized_shape) == (input.shape[-1],)
        ):
            # PyTorch 2.6 rounds Q and K to BF16 before applying the weight.
            x = input.float()
            inv = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
            return (x * inv).to(input.dtype) * weight
        return original(input, normalized_shape, weight, eps)

    F.rms_norm = rms_norm
