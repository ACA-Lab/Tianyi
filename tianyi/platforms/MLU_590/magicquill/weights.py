"""Stage MagicQuill's UNet and ControlNet weights as E4M3 bytes."""

import torch

from tianyi.platforms.MLU_590.fp8 import narrow, widen


@torch.no_grad()
def quantize_weights(module):
    packed_weights = []
    for parameter in module.parameters():
        if parameter.dtype != torch.float16:
            raise ValueError("MagicQuill E4M3 weights require FP16 compute parameters")
        packed = narrow(parameter.detach()).view(torch.uint8)
        value = widen(packed, parameter.dtype)
        if not torch.isfinite(value).all():
            raise ValueError("MagicQuill weight exceeds the E4M3 range")
        parameter.copy_(value)
        packed_weights.append(packed)
    module.e4m3_weights = packed_weights
